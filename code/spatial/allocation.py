"""Convert grid coordinates and build the two area-weighted allocation maps."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("USE_PYGEOS", "0")

import duckdb
import geopandas as gpd
import pandas as pd
from coord_convert.transform import gcj2wgs
from shapely.geometry import Point, box

from _common import BASE_DIR, GRID_SIZE_M, METRIC_EPSG, clean_string_series


# GCJ-02 conversion and destination candidate filter

def prepare_grid_candidates(argv=None):
    parser = argparse.ArgumentParser(
        description='Convert GCJ-02 grid centres and retain the park-buffer candidates.'
    )
    parser.add_argument("--coordinates", type=Path, required=True)
    parser.add_argument("--parks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-buffer-m", type=float, default=100.0)
    parser.add_argument("--metric-epsg", type=int, default=32650)
    args = parser.parse_args(argv)

    parks = gpd.read_file(args.parks, encoding="utf-8")
    parks = parks.drop_duplicates(["公园名", "所属区_"]).to_crs(args.metric_epsg)
    buffered = gpd.GeoDataFrame(geometry=parks.geometry.buffer(args.candidate_buffer_m), crs=parks.crs)
    mask = buffered.dissolve().to_crs(4326)[["geometry"]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as target:
        heading = True
        for chunk in pd.read_csv(args.coordinates, dtype={"d_geoid_100": "string"}, chunksize=250000):
            chunk = chunk[["d_geoid_100", "lon", "lat"]].dropna()
            if chunk.empty:
                continue
            pairs = list(zip(*(gcj2wgs(lon, lat) for lon, lat in zip(chunk["lon"], chunk["lat"]))))
            chunk["wgs84_lon"], chunk["wgs84_lat"] = pairs
            points = gpd.GeoDataFrame(chunk, geometry=gpd.points_from_xy(chunk["wgs84_lon"], chunk["wgs84_lat"]), crs=4326)
            selected = gpd.sjoin(points, mask, predicate="within")
            selected[chunk.columns].to_csv(target, index=False, header=heading)
            heading = False
    if heading:
        raise ValueError("No valid coordinate rows were found")


# Destination grid-to-park allocation

def _parse_build_destination_weights_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate d_geoid_100 -> park mapping from park boundaries and 100m grid cells."
    )
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--candidate-grid", type=Path, default=None)
    parser.add_argument("--park-shp", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--grid-size-m", type=float, default=100.0)
    parser.add_argument("--park-buffer-m", type=float, default=10.0)
    parser.add_argument("--metric-epsg", type=int, default=32650)
    return parser.parse_args(argv)


def _resolve_build_destination_weights_paths(args: argparse.Namespace) -> argparse.Namespace:
    args.candidate_grid = args.candidate_grid or args.base_dir / "code" / "grid_park_100m_buffer.csv"
    args.park_shp = args.park_shp or args.base_dir / "北京市公园边界_补充final_date.shp"
    args.output = args.output or args.base_dir / "outputs" / "grid_park_mapping_100m.csv"
    return args


def load_candidate_grid(path: Path) -> gpd.GeoDataFrame:
    grid = pd.read_csv(path, dtype={"d_geoid_100": "string"})
    required = {"d_geoid_100", "wgs84_lon", "wgs84_lat"}
    missing = required - set(grid.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")

    grid = grid.drop_duplicates(subset=["d_geoid_100"]).copy()
    geometry = [Point(xy) for xy in zip(grid["wgs84_lon"], grid["wgs84_lat"])]
    return gpd.GeoDataFrame(grid, geometry=geometry, crs="EPSG:4326")


def load_parks(path: Path, metric_epsg: int, park_buffer_m: float) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    parks = gpd.read_file(path, encoding="utf-8")
    parks = parks.drop_duplicates(subset=["公园名", "所属区_"], keep="first").reset_index(drop=True)
    parks = parks.reset_index(names="park_id_100m")
    parks["park_id_100m"] = parks["park_id_100m"] + 1
    parks = parks.rename(
        columns={
            "序号": "park_seq",
            "公园名": "park_name",
            "所属区_": "district",
        }
    )
    for col in ["park_name", "district"]:
        parks[col] = parks[col].astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
    keep = ["park_seq", "park_id_100m", "park_name", "district", "geometry"]
    parks = parks[keep].copy()
    parks_metric = parks.to_crs(epsg=metric_epsg)
    parks_metric["geometry"] = parks_metric.geometry.buffer(0)
    if park_buffer_m:
        parks_metric["geometry"] = parks_metric.geometry.buffer(park_buffer_m).buffer(0)
    return parks, parks_metric


def make_grid_cells(grid_wgs84: gpd.GeoDataFrame, metric_epsg: int, grid_size_m: float) -> gpd.GeoDataFrame:
    grid_metric_points = grid_wgs84.to_crs(epsg=metric_epsg)
    half = grid_size_m / 2.0
    cells = grid_metric_points.copy()
    cells["geometry"] = [
        box(point.x - half, point.y - half, point.x + half, point.y + half)
        for point in grid_metric_points.geometry
    ]
    cells["grid_area_m2"] = cells.geometry.area
    return cells


def build_center_matches(grid_wgs84: gpd.GeoDataFrame, parks_metric: gpd.GeoDataFrame, metric_epsg: int) -> pd.DataFrame:
    grid_metric_points = grid_wgs84.to_crs(epsg=metric_epsg)
    joined = gpd.sjoin(
        grid_metric_points,
        parks_metric[["park_seq", "park_id_100m", "park_name", "district", "geometry"]],
        how="inner",
        predicate="within",
    )
    return pd.DataFrame(joined.drop(columns=["geometry"], errors="ignore"))


def attach_intersection_weights(
    center_matches: pd.DataFrame,
    grid_cells_metric: gpd.GeoDataFrame,
    parks_metric: gpd.GeoDataFrame,
    park_buffer_m: float,
) -> pd.DataFrame:
    if center_matches.empty:
        raise RuntimeError("No grid centers fall inside park polygons.")

    grid_geom = grid_cells_metric[["d_geoid_100", "geometry", "grid_area_m2"]].copy()
    matches = center_matches.merge(grid_geom, on="d_geoid_100", how="left")
    matches = gpd.GeoDataFrame(matches, geometry="geometry", crs=grid_cells_metric.crs)

    park_geoms = parks_metric.geometry
    matches["park_geometry"] = park_geoms.iloc[matches["index_right"].to_numpy()].to_numpy()
    matches["intersection_area_m2"] = [
        grid_geom.intersection(park_geom).area
        for grid_geom, park_geom in zip(matches.geometry, matches["park_geometry"])
    ]
    matches = pd.DataFrame(matches.drop(columns=["geometry", "park_geometry", "index_right"], errors="ignore"))

    area_sum = matches.groupby("d_geoid_100")["intersection_area_m2"].transform("sum")
    count = matches.groupby("d_geoid_100")["park_id_100m"].transform("count")
    matches["match_count"] = count
    matches["weight"] = matches["intersection_area_m2"] / area_sum
    zero_area = area_sum <= 0
    matches.loc[zero_area, "weight"] = 1.0 / matches.loc[zero_area, "match_count"]
    matches["match_type"] = f"center_within_park_{park_buffer_m:g}m_buffer_area_weighted"
    return matches


def build_mapping(args: argparse.Namespace) -> pd.DataFrame:
    grid = load_candidate_grid(args.candidate_grid)
    _, parks_metric = load_parks(args.park_shp, args.metric_epsg, args.park_buffer_m)
    grid_cells_metric = make_grid_cells(grid, args.metric_epsg, args.grid_size_m)
    center_matches = build_center_matches(grid, parks_metric, args.metric_epsg)
    mapping = attach_intersection_weights(center_matches, grid_cells_metric, parks_metric, args.park_buffer_m)
    keep = [
        "d_geoid_100",
        "lon",
        "lat",
        "wgs84_lon",
        "wgs84_lat",
        "park_seq",
        "park_id_100m",
        "park_name",
        "district",
        "match_type",
        "match_count",
        "grid_area_m2",
        "intersection_area_m2",
        "weight",
    ]
    mapping = mapping[keep].sort_values(["d_geoid_100", "park_seq", "park_id_100m"]).reset_index(drop=True)
    return mapping


def build_destination_weights(argv=None) -> None:
    args = _resolve_build_destination_weights_paths(_parse_build_destination_weights_args(argv))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mapping = build_mapping(args)
    mapping.to_csv(args.output, index=False, encoding="utf-8")

    weight_check = mapping.groupby("d_geoid_100")["weight"].sum()
    print(f"Output: {args.output}")
    print(f"Rows: {len(mapping):,}")
    print(f"Unique destination grids: {mapping['d_geoid_100'].nunique():,}")
    print(f"Unique parks by original seq: {mapping['park_seq'].nunique():,}")
    print(f"Max matched parks per grid: {mapping['match_count'].max():,}")
    print(f"Park buffer m: {args.park_buffer_m:g}")
    print(f"Weight sum min/max: {weight_check.min():.6f} / {weight_check.max():.6f}")
    print(f"Total intersection area m2: {mapping['intersection_area_m2'].sum():,.2f}")
    print("Match types:")
    print(mapping["match_type"].value_counts(dropna=False).to_string())


# Origin grid-to-residential-unit allocation

def _parse_build_origin_weights_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build o_geoid_100 -> unit_id area-weight mapping.")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--grid-coordinates", type=Path, default=None)
    parser.add_argument("--land-to-park", type=Path, default=None)
    parser.add_argument("--unit-boundary", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--unmatched-output", type=Path, default=None)
    parser.add_argument("--qc-output", type=Path, default=None)
    parser.add_argument("--database", type=Path, default=None)
    parser.add_argument("--temp-dir", type=Path, default=None)
    parser.add_argument("--metric-epsg", type=int, default=METRIC_EPSG)
    parser.add_argument("--grid-size-m", type=float, default=GRID_SIZE_M)
    parser.add_argument("--chunk-size", type=int, default=100000)
    parser.add_argument("--limit-origin-grids", type=int, default=None)
    parser.add_argument("--all-grids", action="store_true", help="Map every row in the coordinate table.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _resolve_build_origin_weights_paths(args: argparse.Namespace) -> argparse.Namespace:
    outputs = args.base_dir / "outputs"
    qc = args.base_dir / "qc"
    args.grid_coordinates = args.grid_coordinates or args.base_dir / "beijing_grid100_coordinate_v3(1).txt"
    args.land_to_park = args.land_to_park or outputs / "land_to_park_daily.csv"
    args.unit_boundary = args.unit_boundary or args.base_dir / "external_data" / "unit_boundary" / "beijing_village_units_wgs84.gpkg"
    args.output = args.output or outputs / "grid_to_unit_100m.csv"
    args.unmatched_output = args.unmatched_output or qc / "grid_to_unit_100m_unmatched.csv"
    args.qc_output = args.qc_output or qc / "grid_to_unit_100m_qc.csv"
    args.database = args.database or outputs / "grid_to_unit_100m.duckdb"
    args.temp_dir = args.temp_dir or outputs / "duckdb_grid_to_unit_tmp"
    return args


def load_origin_ids(args: argparse.Namespace) -> pd.Series | None:
    if args.all_grids:
        return None
    con = duckdb.connect(str(args.database))
    args.temp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory='{args.temp_dir.as_posix()}'")
    con.execute("SET preserve_insertion_order=false")
    limit_sql = f"LIMIT {args.limit_origin_grids}" if args.limit_origin_grids else ""
    ids = con.execute(
        f"""
        SELECT DISTINCT o_geoid_100
        FROM read_csv(
          '{args.land_to_park.as_posix()}',
          header=true,
          columns={{
            'ds':'VARCHAR',
            'o_geoid_100':'VARCHAR',
            'park_seq':'DOUBLE',
            'park_id_100m':'BIGINT',
            'park_name':'VARCHAR',
            'district':'VARCHAR',
            'match_type':'VARCHAR',
            'trip_cnt':'DOUBLE',
            'avg_duration':'DOUBLE',
            'avg_distance':'DOUBLE'
          }}
        )
        WHERE o_geoid_100 IS NOT NULL
        ORDER BY o_geoid_100
        {limit_sql}
        """
    ).df()["o_geoid_100"].astype("string")
    con.close()
    return ids


def load_grid_coordinates(args: argparse.Namespace, origin_ids: pd.Series | None) -> pd.DataFrame:
    from coord_convert.transform import gcj2wgs

    grid = pd.read_csv(args.grid_coordinates, dtype={"d_geoid_100": "string"})
    grid = grid.rename(columns={"d_geoid_100": "o_geoid_100", "lon": "o_lon", "lat": "o_lat"})
    grid = grid.drop_duplicates(subset=["o_geoid_100"]).copy()
    if origin_ids is not None:
        grid = grid[grid["o_geoid_100"].isin(set(origin_ids))].copy()
    if args.limit_origin_grids and args.all_grids:
        grid = grid.head(args.limit_origin_grids).copy()
    wgs = grid.apply(lambda row: gcj2wgs(row["o_lon"], row["o_lat"]), axis=1, result_type="expand")
    grid["o_wgs84_lon"] = wgs[0]
    grid["o_wgs84_lat"] = wgs[1]
    return grid[["o_geoid_100", "o_lon", "o_lat", "o_wgs84_lon", "o_wgs84_lat"]].reset_index(drop=True)


def load_units(args: argparse.Namespace) -> gpd.GeoDataFrame:
    units = gpd.read_file(args.unit_boundary)
    required = {"unit_id", "unit_name", "district_code", "geometry"}
    missing = required - set(units.columns)
    if missing:
        raise ValueError(f"{args.unit_boundary} missing required columns: {sorted(missing)}")
    units = units[["unit_id", "unit_name", "district_code", "geometry"]].copy()
    units["unit_id"] = clean_string_series(units["unit_id"])
    units["unit_name"] = clean_string_series(units["unit_name"])
    units["district_code"] = clean_string_series(units["district_code"])
    units = units.to_crs(epsg=args.metric_epsg)
    units["geometry"] = units.geometry.buffer(0)
    return units


def make_cells(chunk: pd.DataFrame, args: argparse.Namespace) -> gpd.GeoDataFrame:
    points = gpd.GeoDataFrame(
        chunk.copy(),
        geometry=[Point(xy) for xy in zip(chunk["o_wgs84_lon"], chunk["o_wgs84_lat"])],
        crs="EPSG:4326",
    ).to_crs(epsg=args.metric_epsg)
    half = args.grid_size_m / 2.0
    points["geometry"] = [box(p.x - half, p.y - half, p.x + half, p.y + half) for p in points.geometry]
    points["grid_area_m2"] = points.geometry.area
    return points


def process_chunk(chunk: pd.DataFrame, units: gpd.GeoDataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    cells = make_cells(chunk, args)
    joined = gpd.sjoin(cells, units, how="left", predicate="intersects")
    matched = joined[joined["index_right"].notna()].copy()
    unmatched_ids = set(cells["o_geoid_100"]) - set(matched["o_geoid_100"])
    unmatched = chunk[chunk["o_geoid_100"].isin(unmatched_ids)].copy()
    if not unmatched.empty:
        unmatched["unmatched_reason"] = "no_unit_intersection"

    if matched.empty:
        return pd.DataFrame(), unmatched

    right_idx = matched["index_right"].astype(int).to_numpy()
    unit_geoms = units.geometry.iloc[right_idx].to_numpy()
    matched["intersection_area_m2"] = [
        geom.intersection(unit_geom).area
        for geom, unit_geom in zip(matched.geometry, unit_geoms)
    ]
    matched = matched[matched["intersection_area_m2"] > 0].copy()
    if matched.empty:
        return pd.DataFrame(), unmatched

    matched["intersection_area_ratio"] = matched["intersection_area_m2"] / matched["grid_area_m2"]
    matched["matched_area_ratio_sum"] = matched.groupby("o_geoid_100")["intersection_area_ratio"].transform("sum")
    matched["unit_weight"] = matched["intersection_area_ratio"] / matched["matched_area_ratio_sum"]
    matched["match_count"] = matched.groupby("o_geoid_100")["unit_id"].transform("count")
    matched["unit_weight_sum"] = matched.groupby("o_geoid_100")["unit_weight"].transform("sum")
    matched["mapping_method"] = "grid_cell_intersection_area_weight_normalized_to_matched_units"
    cols = [
        "o_geoid_100",
        "o_lon",
        "o_lat",
        "o_wgs84_lon",
        "o_wgs84_lat",
        "unit_id",
        "unit_name",
        "district_code",
        "intersection_area_m2",
        "grid_area_m2",
        "intersection_area_ratio",
        "matched_area_ratio_sum",
        "unit_weight",
        "unit_weight_sum",
        "match_count",
        "mapping_method",
    ]
    return pd.DataFrame(matched.drop(columns=["geometry", "index_right"], errors="ignore"))[cols], unmatched


def build_origin_weights(argv=None) -> None:
    args = _resolve_build_origin_weights_paths(_parse_build_origin_weights_args(argv))
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} exists. Pass --overwrite to replace it.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.unmatched_output.parent.mkdir(parents=True, exist_ok=True)

    print("Loading source origin grid IDs...", flush=True)
    origin_ids = load_origin_ids(args)
    print("Loading grid coordinates and converting to WGS84...", flush=True)
    grid = load_grid_coordinates(args, origin_ids)
    requested_origin_count = len(origin_ids) if origin_ids is not None else len(grid)
    missing_coordinate = pd.DataFrame()
    if origin_ids is not None:
        missing_ids = sorted(set(origin_ids.astype(str)) - set(grid["o_geoid_100"].astype(str)))
        if missing_ids:
            missing_coordinate = pd.DataFrame(
                {
                    "o_geoid_100": missing_ids,
                    "o_lon": pd.NA,
                    "o_lat": pd.NA,
                    "o_wgs84_lon": pd.NA,
                    "o_wgs84_lat": pd.NA,
                    "unmatched_reason": "missing_grid_coordinate",
                }
            )
    print(f"Origin grids to map: {len(grid):,}", flush=True)
    if not missing_coordinate.empty:
        print(f"Origin grids missing coordinates: {len(missing_coordinate):,}", flush=True)
    units = load_units(args)
    print(f"Units: {len(units):,}", flush=True)

    if args.output.exists():
        args.output.unlink()
    if args.unmatched_output.exists():
        args.unmatched_output.unlink()

    wrote_header = False
    unmatched_header = False
    if not missing_coordinate.empty:
        missing_coordinate.to_csv(args.unmatched_output, mode="a", header=True, index=False, encoding="utf-8")
        unmatched_header = True
    for start in range(0, len(grid), args.chunk_size):
        chunk = grid.iloc[start : start + args.chunk_size].copy()
        mapping, unmatched = process_chunk(chunk, units, args)
        if not mapping.empty:
            mapping.to_csv(args.output, mode="a", header=not wrote_header, index=False, encoding="utf-8")
            wrote_header = True
        if not unmatched.empty:
            unmatched.to_csv(args.unmatched_output, mode="a", header=not unmatched_header, index=False, encoding="utf-8")
            unmatched_header = True
        print(f"Processed {min(start + args.chunk_size, len(grid)):,}/{len(grid):,}", flush=True)

    if not wrote_header:
        raise RuntimeError("No origin grids matched any unit boundary.")
    mapping_all = pd.read_csv(args.output, dtype={"o_geoid_100": "string", "unit_id": "string"})
    weight = mapping_all.groupby("o_geoid_100", dropna=False)["unit_weight"].sum().reset_index(name="unit_weight_sum")
    qc = pd.DataFrame(
        [
            {"metric": "requested_origin_grids", "value": requested_origin_count},
            {"metric": "coordinate_origin_grids", "value": len(grid)},
            {"metric": "missing_coordinate_origin_grids", "value": len(missing_coordinate)},
            {"metric": "matched_origin_grids", "value": weight["o_geoid_100"].nunique()},
            {"metric": "unmatched_origin_grids", "value": requested_origin_count - weight["o_geoid_100"].nunique()},
            {"metric": "mapping_rows", "value": len(mapping_all)},
            {"metric": "min_weight_sum", "value": weight["unit_weight_sum"].min()},
            {"metric": "max_weight_sum", "value": weight["unit_weight_sum"].max()},
            {"metric": "mean_weight_sum", "value": weight["unit_weight_sum"].mean()},
            {"metric": "multi_unit_origin_grids", "value": int((mapping_all.groupby("o_geoid_100").size() > 1).sum())},
        ]
    )
    qc.to_csv(args.qc_output, index=False, encoding="utf-8")
    print(f"Wrote mapping: {args.output}", flush=True)
    print(f"Wrote unmatched: {args.unmatched_output}", flush=True)
    print(f"Wrote QC: {args.qc_output}", flush=True)
    print(qc.to_string(index=False), flush=True)
