"""Calculate straight-line and OSM network distances for observed OD pairs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("USE_PYGEOS", "0")

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from _common import BASE_DIR, METRIC_EPSG, clean_string_series


def _parse_build_distances_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build distance attributes for observed unit_id -> park_seq OD pairs."
    )
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--unit-fact", type=Path, default=None)
    parser.add_argument("--unit-boundary", type=Path, default=None)
    parser.add_argument("--park-shp", type=Path, default=None)
    parser.add_argument("--drive-graphml", type=Path, default=None)
    parser.add_argument("--walk-graphml", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--qc-output", type=Path, default=None)
    parser.add_argument("--metric-epsg", type=int, default=METRIC_EPSG)
    parser.add_argument("--walk-threshold-km", type=float, default=1.5)
    parser.add_argument("--dijkstra-park-batch-size", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _resolve_build_distances_paths(args: argparse.Namespace) -> argparse.Namespace:
    outputs = args.base_dir / "outputs"
    args.unit_fact = args.unit_fact or outputs / "model_fact_unit_to_park_daily.parquet"
    args.unit_boundary = args.unit_boundary or args.base_dir / "external_data" / "unit_boundary" / "beijing_village_units_wgs84.gpkg"
    args.park_shp = args.park_shp or args.base_dir / "北京市公园边界_补充final_date.shp"
    args.drive_graphml = args.drive_graphml or args.base_dir / "external_data" / "osm" / "beijing_drive.graphml"
    args.walk_graphml = args.walk_graphml or args.base_dir / "external_data" / "osm" / "beijing_walk.graphml"
    args.output = args.output or outputs / "unit_park_od_distance.parquet"
    args.qc_output = args.qc_output or args.base_dir / "qc" / "unit_park_od_distance_qc.csv"
    return args


def load_observed_pairs(args: argparse.Namespace) -> pd.DataFrame:
    if not args.unit_fact.exists():
        raise FileNotFoundError(args.unit_fact)
    con = duckdb.connect()
    pairs = con.execute(
        f"""
        SELECT DISTINCT CAST(unit_id AS VARCHAR) AS unit_id,
                        CAST(park_seq AS BIGINT) AS park_seq
        FROM parquet_scan('{args.unit_fact.as_posix()}')
        ORDER BY park_seq, unit_id
        """
    ).df()
    con.close()
    if pairs.empty:
        raise RuntimeError("No observed unit-to-park pairs found.")
    pairs["unit_id"] = pairs["unit_id"].astype("string")
    pairs["park_seq"] = pairs["park_seq"].astype("int64")
    return pairs


def load_units(args: argparse.Namespace, pair_ids: set[str]) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    units = gpd.read_file(args.unit_boundary)[["unit_id", "geometry"]].copy()
    units["unit_id"] = clean_string_series(units["unit_id"])
    units = units[units["unit_id"].isin(pair_ids)].drop_duplicates("unit_id").copy()
    units_metric = units.to_crs(epsg=args.metric_epsg)
    units_metric["geometry"] = units_metric.geometry.centroid
    units_wgs84 = units_metric.to_crs(epsg=4326)
    return units_metric.reset_index(drop=True), units_wgs84.reset_index(drop=True)


def load_parks(args: argparse.Namespace, pair_ids: set[int]) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    parks = gpd.read_file(args.park_shp, encoding="utf-8")
    parks = parks.drop_duplicates(subset=["公园名", "所属区_"], keep="first").reset_index(drop=True)
    parks = parks.rename(columns={"序号": "park_seq", "公园名": "park_name"})
    parks["park_seq"] = parks["park_seq"].astype(float).astype("Int64")
    parks = parks[parks["park_seq"].isin(pair_ids)][["park_seq", "park_name", "geometry"]].copy()
    parks_metric = parks.to_crs(epsg=args.metric_epsg)
    parks_metric["geometry"] = parks_metric.geometry.buffer(0)
    parks_metric["park_centroid_geometry"] = parks_metric.geometry.centroid
    parks_wgs84 = parks_metric.set_geometry("park_centroid_geometry").to_crs(epsg=4326)
    return parks_metric.reset_index(drop=True), parks_wgs84.reset_index(drop=True)


def validate_pair_dimensions(pairs: pd.DataFrame, units: gpd.GeoDataFrame, parks: gpd.GeoDataFrame) -> None:
    missing_units = set(pairs["unit_id"].astype(str)) - set(units["unit_id"].astype(str))
    missing_parks = set(pairs["park_seq"].astype(int)) - set(parks["park_seq"].astype(int))
    if missing_units:
        raise ValueError(f"Observed pairs reference {len(missing_units):,} units missing from unit boundary.")
    if missing_parks:
        raise ValueError(f"Observed pairs reference {len(missing_parks):,} parks missing from park shapefile.")


def load_graph_snapshot(graphml_path: Path, network_type: str):
    import osmnx as ox

    if not graphml_path.is_file():
        raise FileNotFoundError(f"Archived OSM {network_type} graph not found: {graphml_path}")
    print(f"Loading OSM {network_type} graph: {graphml_path}", flush=True)
    return ox.load_graphml(graphml_path)


def snap_points(graph, points_wgs84: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray]:
    import osmnx as ox

    nodes, distances = ox.distance.nearest_nodes(
        graph,
        X=points_wgs84.geometry.x.to_numpy(),
        Y=points_wgs84.geometry.y.to_numpy(),
        return_dist=True,
    )
    return np.asarray(nodes), np.asarray(distances, dtype="float64")


def build_reversed_csr(graph) -> tuple[object, list[object], dict[object, int]]:
    node_ids = list(graph.nodes)
    node_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids)}
    edge_min: dict[tuple[int, int], float] = {}
    for u, v, data in graph.edges(data=True):
        length = data.get("length")
        if length is None:
            continue
        length = float(length)
        if not np.isfinite(length) or length < 0:
            continue
        key = (node_to_idx[v], node_to_idx[u])
        previous = edge_min.get(key)
        if previous is None or length < previous:
            edge_min[key] = length
    if not edge_min:
        raise RuntimeError("OSM graph has no usable edge length values.")
    rows = np.fromiter((key[0] for key in edge_min), dtype=np.int64)
    cols = np.fromiter((key[1] for key in edge_min), dtype=np.int64)
    data = np.fromiter(edge_min.values(), dtype=np.float64)
    matrix = coo_matrix((data, (rows, cols)), shape=(len(node_ids), len(node_ids))).tocsr()
    return matrix, node_ids, node_to_idx


def build_undirected_csr(graph, node_to_idx: dict[object, int]) -> object:
    edge_min: dict[tuple[int, int], float] = {}
    for u, v, data in graph.edges(data=True):
        length = data.get("length")
        if length is None:
            continue
        length = float(length)
        if not np.isfinite(length) or length < 0:
            continue
        ui = node_to_idx[u]
        vi = node_to_idx[v]
        for key in ((ui, vi), (vi, ui)):
            previous = edge_min.get(key)
            if previous is None or length < previous:
                edge_min[key] = length
    if not edge_min:
        raise RuntimeError("OSM graph has no usable edge length values.")
    rows = np.fromiter((key[0] for key in edge_min), dtype=np.int64)
    cols = np.fromiter((key[1] for key in edge_min), dtype=np.int64)
    data = np.fromiter(edge_min.values(), dtype=np.float64)
    return coo_matrix((data, (rows, cols)), shape=(len(node_to_idx), len(node_to_idx))).tocsr()


def build_route_context(
    network_type: str,
    graphml_path: Path,
    units_wgs84: gpd.GeoDataFrame,
    parks_wgs84: gpd.GeoDataFrame,
) -> dict[str, object]:
    graph = load_graph_snapshot(graphml_path, network_type)
    unit_nodes, unit_snap = snap_points(graph, units_wgs84)
    park_nodes, park_snap = snap_points(graph, parks_wgs84)
    reversed_graph, _, node_to_idx = build_reversed_csr(graph)
    undirected_graph = build_undirected_csr(graph, node_to_idx)
    return {
        "network_type": network_type,
        "graph": graph,
        "reversed_graph": reversed_graph,
        "undirected_graph": undirected_graph,
        "node_to_idx": node_to_idx,
        "unit_nodes": unit_nodes,
        "park_nodes": park_nodes,
        "unit_snap": unit_snap,
        "park_snap": park_snap,
    }


def compute_batch_distances(
    context: dict[str, object],
    batch_park_ids: list[int],
    park_row: dict[int, int],
    matrix_key: str = "reversed_graph",
) -> np.ndarray:
    node_to_idx = context["node_to_idx"]
    park_nodes = context["park_nodes"]
    source_indices = [node_to_idx[park_nodes[park_row[int(pid)]]] for pid in batch_park_ids]
    network_distances = dijkstra(
        context[matrix_key],
        directed=True,
        indices=source_indices,
        return_predecessors=False,
    )
    if network_distances.ndim == 1:
        network_distances = network_distances[None, :]
    return network_distances


def extract_routes(
    context: dict[str, object],
    network_distances: np.ndarray,
    batch_idx: int,
    unit_indices: np.ndarray,
    park_idx: int,
) -> dict[str, np.ndarray | str | float]:
    row_count = len(unit_indices)
    node_to_idx = context["node_to_idx"]
    unit_nodes = context["unit_nodes"]
    park_nodes = context["park_nodes"]
    unit_snap = context["unit_snap"]
    park_snap = context["park_snap"]
    unit_node_values = unit_nodes[unit_indices]
    unit_node_indices = np.fromiter(
        (node_to_idx[value] if value in node_to_idx else -1 for value in unit_node_values),
        dtype=np.int64,
        count=row_count,
    )
    valid_node = unit_node_indices >= 0
    distance_m = np.full(row_count, np.inf, dtype="float64")
    distance_m[valid_node] = network_distances[batch_idx, unit_node_indices[valid_node]]
    available = np.isfinite(distance_m)
    km = np.full(row_count, np.nan, dtype="float64")
    km[available] = distance_m[available] / 1000.0
    with_snap_km = np.full(row_count, np.nan, dtype="float64")
    with_snap_km[available] = (
        km[available]
        + unit_snap[unit_indices][available] / 1000.0
        + float(park_snap[park_idx]) / 1000.0
    )
    return {
        "km": km,
        "with_snap_km": with_snap_km,
        "available": available,
        "unit_node": np.asarray([str(value) for value in unit_node_values], dtype=object),
        "park_node": str(park_nodes[park_idx]),
        "unit_snap_m": unit_snap[unit_indices],
        "park_snap_m": float(park_snap[park_idx]),
    }


def select_by_mask(walk_values: np.ndarray, drive_values: np.ndarray, use_walk: np.ndarray) -> np.ndarray:
    selected = drive_values.copy()
    selected[use_walk] = walk_values[use_walk]
    return selected


def ratio_to_euclidean(distance_km: np.ndarray, available: np.ndarray, centroid_km: np.ndarray) -> np.ndarray:
    ratio = np.full(len(distance_km), np.nan, dtype="float64")
    ratio_valid = available & (centroid_km > 0)
    ratio[ratio_valid] = distance_km[ratio_valid] / centroid_km[ratio_valid]
    return ratio


def apply_undirected_fallback(
    primary: dict[str, np.ndarray | str | float],
    fallback: dict[str, np.ndarray | str | float],
) -> dict[str, np.ndarray | str | float]:
    final = {
        "km": primary["km"].copy(),
        "with_snap_km": primary["with_snap_km"].copy(),
        "available": primary["available"].copy(),
        "unit_node": primary["unit_node"],
        "park_node": primary["park_node"],
        "unit_snap_m": primary["unit_snap_m"],
        "park_snap_m": primary["park_snap_m"],
    }
    use_fallback = (~primary["available"]) & fallback["available"]
    final["km"][use_fallback] = fallback["km"][use_fallback]
    final["with_snap_km"][use_fallback] = fallback["with_snap_km"][use_fallback]
    final["available"][use_fallback] = True
    route_fallback = np.full(len(final["available"]), "none", dtype=object)
    route_fallback[use_fallback] = "undirected_same_network"
    route_fallback[~final["available"]] = "unavailable"
    final["directed_available"] = primary["available"]
    final["route_fallback"] = route_fallback
    return final


def output_schema() -> pa.Schema:
    return pa.schema(
        [
            ("unit_id", pa.string()),
            ("park_seq", pa.int64()),
            ("distance_km", pa.float64()),
            ("inside_park", pa.bool_()),
            ("distance_method", pa.string()),
            ("euclidean_centroid_distance_km", pa.float64()),
            ("euclidean_boundary_distance_km", pa.float64()),
            ("osm_network_distance_km", pa.float64()),
            ("osm_network_distance_with_snap_km", pa.float64()),
            ("osm_network_type", pa.string()),
            ("osm_route_available", pa.bool_()),
            ("osm_unit_node", pa.string()),
            ("osm_park_node", pa.string()),
            ("osm_unit_snap_distance_m", pa.float64()),
            ("osm_park_snap_distance_m", pa.float64()),
            ("osm_route_to_euclidean_ratio", pa.float64()),
            ("osm_route_method", pa.string()),
            ("osm_route_fallback", pa.string()),
            ("osm_directed_route_available", pa.bool_()),
            ("osm_walk_threshold_km", pa.float64()),
            ("osm_walk_distance_km", pa.float64()),
            ("osm_walk_distance_with_snap_km", pa.float64()),
            ("osm_walk_route_available", pa.bool_()),
            ("osm_walk_directed_route_available", pa.bool_()),
            ("osm_drive_distance_km", pa.float64()),
            ("osm_drive_distance_with_snap_km", pa.float64()),
            ("osm_drive_route_available", pa.bool_()),
            ("osm_drive_directed_route_available", pa.bool_()),
            ("osm_drive_to_euclidean_ratio", pa.float64()),
        ]
    )


def build_distances(argv=None) -> None:
    args = _resolve_build_distances_paths(_parse_build_distances_args(argv))
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} exists. Pass --overwrite to replace it.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.qc_output.parent.mkdir(parents=True, exist_ok=True)

    pairs = load_observed_pairs(args)
    units_metric, units_wgs84 = load_units(args, set(pairs["unit_id"].astype(str)))
    parks_metric, parks_wgs84 = load_parks(args, set(pairs["park_seq"].astype(int)))
    validate_pair_dimensions(pairs, units_metric, parks_metric)
    print(
        f"Observed pairs={len(pairs):,}, units={pairs['unit_id'].nunique():,}, parks={pairs['park_seq'].nunique():,}",
        flush=True,
    )

    unit_row = pd.Series(np.arange(len(units_metric)), index=units_metric["unit_id"].astype(str)).to_dict()
    park_row = pd.Series(np.arange(len(parks_metric)), index=parks_metric["park_seq"].astype(int)).to_dict()
    pairs["unit_row"] = pairs["unit_id"].astype(str).map(unit_row).astype("int64")
    pairs["park_row"] = pairs["park_seq"].astype(int).map(park_row).astype("int64")

    walk_context = build_route_context("walk", args.walk_graphml, units_wgs84, parks_wgs84)
    drive_context = build_route_context("drive", args.drive_graphml, units_wgs84, parks_wgs84)

    if args.output.exists():
        args.output.unlink()
    writer = pq.ParquetWriter(args.output, schema=output_schema(), compression="zstd")
    written = 0
    route_available = 0
    try:
        park_ids = sorted(pairs["park_seq"].unique())
        for batch_start in range(0, len(park_ids), args.dijkstra_park_batch_size):
            batch_park_ids = park_ids[batch_start : batch_start + args.dijkstra_park_batch_size]
            walk_distances = compute_batch_distances(walk_context, batch_park_ids, park_row)
            drive_distances = compute_batch_distances(drive_context, batch_park_ids, park_row)
            walk_fallback_distances = compute_batch_distances(
                walk_context, batch_park_ids, park_row, matrix_key="undirected_graph"
            )
            drive_fallback_distances = compute_batch_distances(
                drive_context, batch_park_ids, park_row, matrix_key="undirected_graph"
            )

            frames = []
            for batch_idx, park_seq in enumerate(batch_park_ids):
                pair_chunk = pairs[pairs["park_seq"].eq(park_seq)].copy()
                unit_indices = pair_chunk["unit_row"].to_numpy(dtype=np.int64)
                park_idx = park_row[int(park_seq)]
                unit_points = units_metric.geometry.iloc[unit_indices]
                park_geom = parks_metric.geometry.iloc[park_idx]
                park_centroid = parks_metric["park_centroid_geometry"].iloc[park_idx]
                dx = unit_points.x.to_numpy() - park_centroid.x
                dy = unit_points.y.to_numpy() - park_centroid.y
                centroid_km = np.hypot(dx, dy) / 1000.0
                inside = unit_points.within(park_geom).to_numpy()
                boundary_km = unit_points.distance(park_geom).to_numpy() / 1000.0
                boundary_km[inside] = 0.0

                walk_directed = extract_routes(walk_context, walk_distances, batch_idx, unit_indices, park_idx)
                drive_directed = extract_routes(drive_context, drive_distances, batch_idx, unit_indices, park_idx)
                walk_fallback = extract_routes(walk_context, walk_fallback_distances, batch_idx, unit_indices, park_idx)
                drive_fallback = extract_routes(drive_context, drive_fallback_distances, batch_idx, unit_indices, park_idx)
                walk = apply_undirected_fallback(walk_directed, walk_fallback)
                drive = apply_undirected_fallback(drive_directed, drive_fallback)
                use_walk = centroid_km < args.walk_threshold_km
                network_type = np.where(use_walk, "walk", "drive")
                osm_km = select_by_mask(walk["km"], drive["km"], use_walk)
                osm_with_snap_km = select_by_mask(walk["with_snap_km"], drive["with_snap_km"], use_walk)
                available = select_by_mask(walk["available"], drive["available"], use_walk)
                directed_available = select_by_mask(walk["directed_available"], drive["directed_available"], use_walk)
                route_fallback_label = select_by_mask(walk["route_fallback"], drive["route_fallback"], use_walk)
                unit_node = select_by_mask(walk["unit_node"], drive["unit_node"], use_walk)
                park_node = np.full(len(pair_chunk), drive["park_node"], dtype=object)
                park_node[use_walk] = walk["park_node"]
                unit_snap_m = select_by_mask(walk["unit_snap_m"], drive["unit_snap_m"], use_walk)
                park_snap_m = np.full(len(pair_chunk), drive["park_snap_m"], dtype="float64")
                park_snap_m[use_walk] = walk["park_snap_m"]
                route_ratio = ratio_to_euclidean(osm_km, available, centroid_km)
                drive_ratio = ratio_to_euclidean(drive["km"], drive["available"], centroid_km)
                route_method = np.where(
                    use_walk,
                    "unit_centroid_node_to_park_centroid_node_shortest_walk_length",
                    "unit_centroid_node_to_park_centroid_node_shortest_drive_length",
                ).astype(object)
                route_method[route_fallback_label == "undirected_same_network"] = np.where(
                    use_walk[route_fallback_label == "undirected_same_network"],
                    "unit_centroid_node_to_park_centroid_node_shortest_walk_length_undirected_fallback",
                    "unit_centroid_node_to_park_centroid_node_shortest_drive_length_undirected_fallback",
                )
                frame = pd.DataFrame(
                    {
                        "unit_id": pair_chunk["unit_id"].astype(str).to_numpy(),
                        "park_seq": pair_chunk["park_seq"].astype("int64").to_numpy(),
                        "distance_km": boundary_km,
                        "inside_park": inside,
                        "distance_method": "unit_centroid_to_park_boundary",
                        "euclidean_centroid_distance_km": centroid_km,
                        "euclidean_boundary_distance_km": boundary_km,
                        "osm_network_distance_km": osm_km,
                        "osm_network_distance_with_snap_km": osm_with_snap_km,
                        "osm_network_type": network_type,
                        "osm_route_available": available,
                        "osm_unit_node": unit_node,
                        "osm_park_node": park_node,
                        "osm_unit_snap_distance_m": unit_snap_m,
                        "osm_park_snap_distance_m": park_snap_m,
                        "osm_route_to_euclidean_ratio": route_ratio,
                        "osm_route_method": route_method,
                        "osm_route_fallback": route_fallback_label,
                        "osm_directed_route_available": directed_available,
                        "osm_walk_threshold_km": args.walk_threshold_km,
                        "osm_walk_distance_km": walk["km"],
                        "osm_walk_distance_with_snap_km": walk["with_snap_km"],
                        "osm_walk_route_available": walk["available"],
                        "osm_walk_directed_route_available": walk["directed_available"],
                        "osm_drive_distance_km": drive["km"],
                        "osm_drive_distance_with_snap_km": drive["with_snap_km"],
                        "osm_drive_route_available": drive["available"],
                        "osm_drive_directed_route_available": drive["directed_available"],
                        "osm_drive_to_euclidean_ratio": drive_ratio,
                    }
                )
                frames.append(frame)
                route_available += int(available.sum())

            out = pd.concat(frames, ignore_index=True)
            writer.write_table(pa.Table.from_pandas(out, schema=output_schema(), preserve_index=False))
            written += len(out)
            print(
                f"Processed parks {min(batch_start + len(batch_park_ids), len(park_ids)):,}/{len(park_ids):,}; "
                f"rows={written:,}",
                flush=True,
            )
    finally:
        writer.close()

    qc = pd.DataFrame(
        [
            {"metric": "observed_pair_rows", "value": len(pairs)},
            {"metric": "output_rows", "value": written},
            {"metric": "unit_count", "value": pairs["unit_id"].nunique()},
            {"metric": "park_count", "value": pairs["park_seq"].nunique()},
            {"metric": "osm_route_available_rows", "value": route_available},
            {"metric": "osm_route_unavailable_rows", "value": written - route_available},
            {"metric": "osm_walk_threshold_km", "value": args.walk_threshold_km},
        ]
    )
    qc.to_csv(args.qc_output, index=False, encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)
    print(f"Wrote {args.qc_output}", flush=True)
