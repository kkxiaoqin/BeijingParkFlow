"""Build the park inventory, park-level attributes and buffer summaries."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("USE_PYGEOS", "0")

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterstats import zonal_stats
from shapely.geometry import Point

from _common import (
    BASE_DIR,
    LULC_CLASSES,
    METRIC_EPSG,
    classify_poi_category,
    clean_string_series,
    density_to_count_raster,
    pixel_area_m2_at_latitude,
    poi_mix_entropy,
)


# Park inventory

def _parse_prepare_park_inventory_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the park inventory and its attribute lookup table.")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--park-shp", type=Path, default=None)
    parser.add_argument("--park-population", type=Path, default=None)
    parser.add_argument("--park-output", type=Path, default=None)
    parser.add_argument("--metric-epsg", type=int, default=32650)
    return parser.parse_args(argv)


def _resolve_prepare_park_inventory_paths(args: argparse.Namespace) -> argparse.Namespace:
    args.park_shp = args.park_shp or args.base_dir / "北京市公园边界_补充final_date.shp"
    args.park_population = (
        args.park_population
        or args.base_dir / "external_data" / "population" / "park_population_all_ages_stats.csv"
    )
    args.park_output = args.park_output or args.base_dir / "outputs" / "park_attributes.csv"
    return args


def build_park_attributes(args: argparse.Namespace) -> pd.DataFrame:
    parks = gpd.read_file(args.park_shp, encoding="utf-8")
    parks = parks.drop_duplicates(subset=["公园名", "所属区_"], keep="first").reset_index(drop=True)
    parks = parks.rename(
        columns={
            "序号": "park_seq",
            "公园名": "park_name",
            "所属区_": "district",
            "类型": "park_type",
            "级别": "park_level",
            "地址": "address",
            "final_date": "final_date",
        }
    )
    for col in ["park_name", "district", "park_type", "park_level", "address"]:
        if col in parks.columns:
            parks[col] = parks[col].astype("string").str.replace(r"\s+", " ", regex=True).str.strip()

    parks_metric = parks.to_crs(epsg=args.metric_epsg)
    parks["park_area_m2"] = parks_metric.geometry.area
    centroids = parks_metric.geometry.centroid.to_crs(epsg=4326)
    parks["park_centroid_lon"] = centroids.x
    parks["park_centroid_lat"] = centroids.y

    keep = [
        "park_seq",
        "park_name",
        "district",
        "park_type",
        "park_level",
        "address",
        "final_date",
        "park_area_m2",
        "park_centroid_lon",
        "park_centroid_lat",
    ]
    park_attr = pd.DataFrame(parks[[c for c in keep if c in parks.columns]].copy())

    if args.park_population.exists():
        pop = pd.read_csv(args.park_population)
        pop = pop.rename(columns={"序号": "park_seq", "所属区_": "population_source_district", "公园名": "population_source_park_name"})
        pop_cols = [
            c
            for c in pop.columns
            if c == "park_seq"
            or c.startswith("park_")
            or c.startswith("buffer_")
            or c in {"population_source_district", "population_source_park_name"}
        ]
        pop = pop[pop_cols].drop_duplicates(subset=["park_seq"])
        park_attr = park_attr.merge(pop, on="park_seq", how="left")

    return park_attr.sort_values(["park_seq", "park_name"]).reset_index(drop=True)


def prepare_park_inventory(argv=None) -> None:
    args = _resolve_prepare_park_inventory_paths(_parse_prepare_park_inventory_args(argv))
    args.park_output.parent.mkdir(parents=True, exist_ok=True)
    park_attr = build_park_attributes(args)
    park_attr.to_csv(args.park_output, index=False, encoding="utf-8")
    print(f"Wrote park attributes: {args.park_output}")
    print(f"Park rows: {len(park_attr):,}")
    print(f"Population columns joined: {sum(c.startswith(('park_', 'buffer_')) for c in park_attr.columns):,}")


# Park-level model attributes

POP_RASTERS = {
    "park_pop_total": "population_total_pop.tif",
    "park_age0_14_total": "population_age0_14.tif",
    "park_age15_59_total": "population_age15_59.tif",
    "park_age60_64_total": "population_age60_64.tif",
    "park_age65above_total": "population_age65above.tif",
}


def _parse_build_park_features_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build park_model_features.csv.")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--park-shp", type=Path, default=None)
    parser.add_argument("--park-attributes", type=Path, default=None)
    parser.add_argument("--poi-file", type=Path, default=None)
    parser.add_argument("--lulc-raster", type=Path, default=None)
    parser.add_argument("--population-dir", type=Path, default=None)
    parser.add_argument("--population-count-dir", type=Path, default=None)
    parser.add_argument("--house-points", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--metric-epsg", type=int, default=METRIC_EPSG)
    parser.add_argument("--rebuild-population-counts", action="store_true")
    parser.add_argument("--skip-population", action="store_true")
    parser.add_argument("--skip-lulc", action="store_true")
    parser.add_argument("--skip-poi", action="store_true")
    parser.add_argument("--skip-house-price", action="store_true")
    return parser.parse_args(argv)


def _resolve_build_park_features_paths(args: argparse.Namespace) -> argparse.Namespace:
    args.park_shp = args.park_shp or args.base_dir / "北京市公园边界_补充final_date.shp"
    args.park_attributes = args.park_attributes or args.base_dir / "outputs" / "park_attributes.csv"
    args.poi_file = args.poi_file or args.base_dir / "external_data" / "poi" / "POI_WGS84_20251215_beijing_poi.csv"
    args.lulc_raster = args.lulc_raster or args.base_dir / "external_data" / "lulc" / "esri_lulc_beijing_2025.tif"
    args.population_dir = args.population_dir or args.base_dir / "external_data" / "population" / "age_stratified_population_100m"
    args.population_count_dir = args.population_count_dir or args.base_dir / "external_data" / "population" / "aspect_population_counts"
    args.house_points = args.house_points or args.base_dir / "external_data" / "house_price" / "anjuke_community_points_with_unit.csv"
    args.output = args.output or args.base_dir / "outputs" / "park_model_features.csv"
    return args


def load_parks(args: argparse.Namespace) -> gpd.GeoDataFrame:
    parks = gpd.read_file(args.park_shp, encoding="utf-8")
    parks = parks.drop_duplicates(subset=["公园名", "所属区_"], keep="first").reset_index(drop=True)
    parks = parks.rename(columns={"序号": "park_seq", "公园名": "park_name", "所属区_": "district", "类型": "park_type", "级别": "park_level", "地址": "address"})
    for col in ["park_name", "district", "park_type", "park_level", "address"]:
        if col in parks.columns:
            parks[col] = clean_string_series(parks[col])
    parks["park_seq"] = parks["park_seq"].astype(float).astype("Int64")
    parks_metric = parks.to_crs(epsg=args.metric_epsg)
    parks["park_area_m2_calc"] = parks_metric.geometry.area
    parks["park_area_km2_calc"] = parks["park_area_m2_calc"] / 1_000_000
    parks["park_area_hectare_calc"] = parks["park_area_m2_calc"] / 10_000
    parks["park_equivalent_radius_m"] = np.sqrt(parks["park_area_m2_calc"] / math.pi)
    centroids = parks_metric.geometry.centroid.to_crs(epsg=4326)
    parks["park_centroid_lon_calc"] = centroids.x
    parks["park_centroid_lat_calc"] = centroids.y
    parks["park_type_encoded"] = parks["park_type"].astype("category").cat.codes.where(parks["park_type"].notna(), np.nan)
    parks["park_level_encoded"] = parks["park_level"].astype("category").cat.codes.where(parks["park_level"].notna(), np.nan)
    for dist in [300, 500, 1000]:
        buf = parks_metric.geometry.buffer(dist).buffer(0)
        parks[f"park_buffer_{dist}m_total_km2"] = buf.area / 1_000_000
        parks[f"park_buffer_{dist}m_pure_km2"] = (buf.area - parks_metric.geometry.area) / 1_000_000
    cols = [
        "park_seq",
        "park_name",
        "district",
        "park_type",
        "park_level",
        "address",
        "park_type_encoded",
        "park_level_encoded",
        "park_area_m2_calc",
        "park_area_km2_calc",
        "park_area_hectare_calc",
        "park_equivalent_radius_m",
        "park_centroid_lon_calc",
        "park_centroid_lat_calc",
        "park_buffer_300m_total_km2",
        "park_buffer_500m_total_km2",
        "park_buffer_1000m_total_km2",
        "park_buffer_300m_pure_km2",
        "park_buffer_500m_pure_km2",
        "park_buffer_1000m_pure_km2",
        "geometry",
    ]
    return parks[cols].copy()


def merge_existing_attributes(features: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if not args.park_attributes.exists():
        return features
    attr = pd.read_csv(args.park_attributes)
    attr["park_seq"] = attr["park_seq"].astype(float).astype("Int64")
    stale_park_population_cols = [
        c
        for c in attr.columns
        if c.startswith("park_age")
        or c in {"park_total_pop_total", "park_total_pop_mean"}
    ]
    attr = attr.drop(columns=stale_park_population_cols, errors="ignore")
    duplicate = set(features.columns) & set(attr.columns) - {"park_seq"}
    attr = attr.rename(columns={c: f"{c}_existing" for c in duplicate})
    merged = features.merge(attr, on="park_seq", how="left")
    buffer_age_total_cols = [
        "buffer_age0_14_total",
        "buffer_age15_59_total",
        "buffer_age60_64_total",
        "buffer_age65above_total",
    ]
    if all(col in merged.columns for col in buffer_age_total_cols):
        if "buffer_total_pop_total" in merged.columns:
            merged["buffer_total_pop_total_direct_estimate"] = merged["buffer_total_pop_total"]
        merged["buffer_total_pop_total"] = merged[buffer_age_total_cols].sum(
            axis=1,
            min_count=len(buffer_age_total_cols),
        )
        merged["buffer_pop_total_method"] = "sum_of_age_groups"
        total = merged["buffer_total_pop_total"]
        for col in buffer_age_total_cols:
            ratio_col = col.replace("_total", "_ratio")
            merged[ratio_col] = np.where(total > 0, merged[col] / total, np.nan)
    return merged


def add_lulc(features: pd.DataFrame, parks: gpd.GeoDataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if args.skip_lulc or not args.lulc_raster.exists():
        return features
    targets = {"park": parks.geometry}
    parks_metric = parks.to_crs(epsg=args.metric_epsg)
    for dist in [500, 1000]:
        targets[f"park_buffer_{dist}m"] = parks_metric.geometry.buffer(dist).to_crs(epsg=4326)
    for prefix, geoms in targets.items():
        print(f"Zonal stats LULC: {prefix}", flush=True)
        stats = zonal_stats(geoms, args.lulc_raster.as_posix(), categorical=True, nodata=0, all_touched=False)
        with rasterio.open(args.lulc_raster) as src:
            pixel_areas_m2 = [
                pixel_area_m2_at_latitude(src, geom.representative_point().y)
                for geom in geoms
            ]
        rows = []
        for stat, pixel_area_m2 in zip(stats, pixel_areas_m2):
            total = sum(stat.get(code, 0) for code in LULC_CLASSES)
            row = {f"{prefix}_lulc_pixel_area_m2_at_zone": pixel_area_m2}
            for code, name in LULC_CLASSES.items():
                count = stat.get(code, 0)
                row[f"{prefix}_lulc_{name}_m2"] = count * pixel_area_m2
                row[f"{prefix}_lulc_{name}_ratio"] = count / total if total else np.nan
            rows.append(row)
        features = pd.concat([features.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    return features


def park_density_mean_col(total_col: str) -> str:
    if total_col == "park_pop_total":
        return "park_pop_density_persons_per_ha_mean"
    return total_col.replace("_total", "_density_persons_per_ha_mean")


def add_population(features: pd.DataFrame, parks: gpd.GeoDataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if args.skip_population:
        return features
    for out_col, filename in POP_RASTERS.items():
        density_raster = args.population_dir / filename
        if not density_raster.exists():
            print(f"Skip missing population density raster: {density_raster}", flush=True)
            continue
        count_raster = args.population_count_dir / filename.replace(".tif", "_people_count.tif")
        print(f"Convert ASPECT density to people counts: {density_raster.name}", flush=True)
        count_raster = density_to_count_raster(density_raster, count_raster, args.rebuild_population_counts)
        print(f"Zonal stats park population count: {count_raster.name}", flush=True)
        count_stats = zonal_stats(
            parks.geometry,
            count_raster.as_posix(),
            stats=["sum"],
            nodata=-9999.0,
            all_touched=True,
        )
        density_stats = zonal_stats(
            parks.geometry,
            density_raster.as_posix(),
            stats=["mean"],
            nodata=None,
            all_touched=True,
        )
        features[out_col] = [s.get("sum", np.nan) for s in count_stats]
        features[park_density_mean_col(out_col)] = [s.get("mean", np.nan) for s in density_stats]
    if "park_pop_total" in features.columns:
        features["park_pop_total_direct_estimate"] = features["park_pop_total"]
    age_total_cols = ["park_age0_14_total", "park_age15_59_total", "park_age60_64_total", "park_age65above_total"]
    if all(col in features.columns for col in age_total_cols):
        features["park_pop_total"] = features[age_total_cols].sum(axis=1, min_count=len(age_total_cols))
        features["park_pop_total_method"] = "sum_of_age_groups"
    if "park_pop_total" in features.columns:
        features["park_population_unit"] = "persons"
        features["park_population_source_unit"] = "ASPECT density persons_per_hectare converted to pixel people counts"
        total = features["park_pop_total"]
        for col in age_total_cols:
            if col in features.columns:
                features[col.replace("_total", "_ratio")] = np.where(total > 0, features[col] / total, np.nan)
    return features


def load_poi(args: argparse.Namespace) -> gpd.GeoDataFrame:
    usecols = ["longitude", "latitude", "std_tag", "di_tag", "ext_tag"]
    poi = pd.read_csv(args.poi_file, usecols=usecols, encoding="utf-8-sig")
    poi["longitude"] = pd.to_numeric(poi["longitude"], errors="coerce")
    poi["latitude"] = pd.to_numeric(poi["latitude"], errors="coerce")
    poi = poi.dropna(subset=["longitude", "latitude"]).copy()
    poi = poi[(poi["longitude"].between(115, 118)) & (poi["latitude"].between(39, 42))].copy()
    poi["poi_category"] = poi["std_tag"].fillna(poi["di_tag"]).fillna(poi["ext_tag"]).map(classify_poi_category)
    return gpd.GeoDataFrame(
        poi[["poi_category", "std_tag", "di_tag", "ext_tag"]],
        geometry=[Point(xy) for xy in zip(poi["longitude"], poi["latitude"])],
        crs="EPSG:4326",
    )


def add_poi(features: pd.DataFrame, parks: gpd.GeoDataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if args.skip_poi or not args.poi_file.exists():
        return features
    poi = load_poi(args).to_crs(epsg=args.metric_epsg)
    parks_metric = parks.to_crs(epsg=args.metric_epsg)
    pieces = []
    for dist in [0, 300, 500, 1000]:
        print(f"POI join for park buffer {dist}m", flush=True)
        zones = parks_metric[["park_seq", "geometry"]].copy()
        if dist > 0:
            zones["geometry"] = zones.geometry.buffer(dist).buffer(0)
        joined = gpd.sjoin(poi, zones, how="inner", predicate="within")
        if joined.empty:
            continue
        counts = joined.groupby(["park_seq", "poi_category"], dropna=False).size().reset_index(name="count")
        wide = counts.pivot_table(index="park_seq", columns="poi_category", values="count", fill_value=0, aggfunc="sum")
        label = "inside" if dist == 0 else f"{dist}m"
        wide.columns = [f"park_poi_{label}_{c}_count" for c in wide.columns]
        wide[f"park_poi_{label}_total_count"] = wide.sum(axis=1)
        wide[f"park_poi_{label}_mix"] = counts.groupby("park_seq")["count"].apply(poi_mix_entropy)
        text = joined[["std_tag", "di_tag", "ext_tag"]].astype("string").fillna("").agg(" ".join, axis=1)
        joined["is_bus_station"] = text.str.contains("公交", regex=False)
        joined["is_metro_station"] = text.str.contains("地铁|轨道", regex=True)
        transport = joined.groupby("park_seq").agg(
            **{
                f"park_bus_stations_{label}": ("is_bus_station", "sum"),
                f"park_metro_stations_{label}": ("is_metro_station", "sum"),
            }
        )
        pieces.append(wide.join(transport, how="left").reset_index())
    out = features
    for piece in pieces:
        out = out.merge(piece, on="park_seq", how="left")
    poi_cols = [c for c in out.columns if c.startswith("park_poi_") or c.startswith("park_bus_") or c.startswith("park_metro_")]
    out[poi_cols] = out[poi_cols].fillna(0)
    return out


def add_house_price(features: pd.DataFrame, parks: gpd.GeoDataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if args.skip_house_price or not args.house_points.exists():
        return features
    house = pd.read_csv(args.house_points, encoding="utf-8-sig")
    lon_col, lat_col = "longitude_wgs84", "latitude_wgs84"
    price_col = "average"
    if lon_col not in house.columns or lat_col not in house.columns or price_col not in house.columns:
        return features
    house[price_col] = pd.to_numeric(house[price_col], errors="coerce")
    house = house.dropna(subset=[lon_col, lat_col, price_col]).copy()
    house_gdf = gpd.GeoDataFrame(
        house[[price_col]],
        geometry=[Point(xy) for xy in zip(house[lon_col], house[lat_col])],
        crs="EPSG:4326",
    ).to_crs(epsg=args.metric_epsg)
    parks_metric = parks.to_crs(epsg=args.metric_epsg)
    zones = parks_metric[["park_seq", "geometry"]].copy()
    zones["geometry"] = zones.geometry.buffer(1250).buffer(0)
    joined = gpd.sjoin(house_gdf, zones, how="inner", predicate="within")
    stats = joined.groupby("park_seq")[price_col].agg(
        park_house_price_mean="mean",
        park_house_price_median="median",
        park_house_price_min="min",
        park_house_price_max="max",
        park_house_count="count",
    ).reset_index()
    return features.merge(stats, on="park_seq", how="left")


def build_park_features(argv=None) -> None:
    args = _resolve_build_park_features_paths(_parse_build_park_features_args(argv))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    parks = load_parks(args)
    features = pd.DataFrame(parks.drop(columns=["geometry"]))
    features = merge_existing_attributes(features, args)
    features = add_population(features, parks, args)
    features = add_lulc(features, parks, args)
    features = add_poi(features, parks, args)
    features = add_house_price(features, parks, args)
    features.to_csv(args.output, index=False, encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)
    print(f"Rows: {len(features):,}; columns: {len(features.columns):,}", flush=True)
