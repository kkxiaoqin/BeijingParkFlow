"""Prepare residential units and attach housing, population, land-cover and POI attributes."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("USE_PYGEOS", "0")

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterstats import zonal_stats
from shapely import force_2d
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


# Residential boundaries and housing sources

BOUNDARY_SHP = Path(os.environ.get("PARK_OD_RAW_UNIT_BOUNDARY", BASE_DIR / "inputs" / "residential_boundaries.shp"))
HOUSE_PRICE_CSV = Path(os.environ.get("PARK_OD_HOUSING_2025", BASE_DIR / "inputs" / "housing_2025.csv"))
LIANJIA_2019_CSV = Path(os.environ.get("PARK_OD_HOUSING_2019", BASE_DIR / "inputs" / "housing_2019.csv"))

UNIT_DIR = BASE_DIR / "external_data" / "unit_boundary"
HOUSE_DIR = BASE_DIR / "external_data" / "house_price"
OUTPUT_DIR = BASE_DIR / "outputs"


def prepare_unit_boundary() -> tuple[gpd.GeoDataFrame, dict[str, object]]:
    gdf = gpd.read_file(BOUNDARY_SHP)
    gdf["geometry"] = gdf.geometry.apply(force_2d)
    gdf["unit_id"] = gdf["XZQDM"].astype(str)
    gdf["unit_name"] = gdf["XZQMC"].astype(str)
    gdf["district_code"] = gdf["unit_id"].str[:6]
    projected = gdf.to_crs(32650)
    gdf["area_m2"] = projected.geometry.area
    centroids = projected.centroid.to_crs(4326)
    gdf["centroid_lon"] = centroids.x
    gdf["centroid_lat"] = centroids.y

    clean_cols = [
        "unit_id",
        "unit_name",
        "district_code",
        "BSM",
        "SHAPE_Leng",
        "SHAPE_Area",
        "面",
        "area_m2",
        "centroid_lon",
        "centroid_lat",
        "geometry",
    ]
    UNIT_DIR.mkdir(parents=True, exist_ok=True)
    clean_path = UNIT_DIR / "beijing_village_units_wgs84.gpkg"
    gdf[clean_cols].to_file(clean_path, layer="beijing_village_units", driver="GPKG")

    summary = {
        "rows": len(gdf),
        "crs": str(gdf.crs),
        "unit_id_unique": int(gdf["unit_id"].nunique()),
        "valid_geometries": int(gdf.geometry.is_valid.sum()),
        "bounds": tuple(round(float(x), 6) for x in gdf.total_bounds),
        "area_m2_median": round(float(gdf["area_m2"].median()), 2),
        "area_m2_mean": round(float(gdf["area_m2"].mean()), 2),
        "area_m2_min": round(float(gdf["area_m2"].min()), 2),
        "area_m2_max": round(float(gdf["area_m2"].max()), 2),
        "clean_path": str(clean_path),
    }
    return gdf, summary


def add_rank_pct(series: pd.Series) -> pd.Series:
    return series.rank(pct=True)


def prepare_house_price_2025(units: gpd.GeoDataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    df = pd.read_csv(HOUSE_PRICE_CSV, encoding="gb18030")
    df["average"] = pd.to_numeric(df["average"], errors="coerce")
    df = df.dropna(subset=["longitude_wgs84", "latitude_wgs84"]).copy()
    points = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["longitude_wgs84"], df["latitude_wgs84"]),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(
        points,
        units[["unit_id", "unit_name", "district_code", "geometry"]],
        predicate="within",
        how="left",
    ).drop(columns=["geometry", "index_right"])

    HOUSE_DIR.mkdir(parents=True, exist_ok=True)
    detailed_path = HOUSE_DIR / "anjuke_community_points_with_unit.csv"
    joined.to_csv(detailed_path, index=False, encoding="utf-8-sig")

    agg = (
        joined.dropna(subset=["unit_id", "average"])
        .groupby(["unit_id", "unit_name", "district_code"], as_index=False)
        .agg(
            house_price_community_count=("average", "size"),
            house_price_mean=("average", "mean"),
            house_price_median=("average", "median"),
            house_price_min=("average", "min"),
            house_price_max=("average", "max"),
        )
    )
    for col in ["house_price_mean", "house_price_median", "house_price_min", "house_price_max"]:
        agg[col] = agg[col].round(2)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    agg_path = OUTPUT_DIR / "unit_house_price_2025.csv"
    agg.to_csv(agg_path, index=False, encoding="utf-8-sig")

    return agg, {
        "rows": len(df),
        "encoding": "gb18030",
        "coords_missing": int(df[["longitude_wgs84", "latitude_wgs84"]].isna().any(axis=1).sum()),
        "points_with_unit": int(joined["unit_id"].notna().sum()),
        "points_without_unit": int(joined["unit_id"].isna().sum()),
        "unit_rows_with_house_price": len(agg),
        "detailed_path": str(detailed_path),
        "agg_path": str(agg_path),
    }


def prepare_lianjia_2019(units: gpd.GeoDataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    df = pd.read_csv(LIANJIA_2019_CSV, encoding="utf-8-sig")
    df["lianjia_2019_unit_price"] = pd.to_numeric(df["单价（元/平米）"], errors="coerce")
    df["lianjia_2019_total_price_wan"] = pd.to_numeric(df["总价（万元）"], errors="coerce")
    df["lianjia_2019_area_m2"] = pd.to_numeric(df["面积"], errors="coerce")
    df["lianjia_2019_deal_date"] = pd.to_datetime(df["成交时间"], errors="coerce")
    df = df.dropna(subset=["wgs84lng", "wgs84lat", "lianjia_2019_unit_price"]).copy()

    raw_rows = len(df)
    df = df[
        (df["wgs84lng"].between(115.0, 118.0))
        & (df["wgs84lat"].between(39.0, 41.5))
        & (df["lianjia_2019_unit_price"] > 0)
        & (~df["户型"].astype(str).str.contains("车位", na=False))
    ].copy()

    points = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["wgs84lng"], df["wgs84lat"]),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(
        points,
        units[["unit_id", "unit_name", "district_code", "geometry"]],
        predicate="within",
        how="left",
    ).drop(columns=["geometry", "index_right"])

    HOUSE_DIR.mkdir(parents=True, exist_ok=True)
    detailed_path = HOUSE_DIR / "lianjia_2019_transactions_with_unit.csv"
    joined.to_csv(detailed_path, index=False, encoding="utf-8-sig")

    agg = (
        joined.dropna(subset=["unit_id", "lianjia_2019_unit_price"])
        .groupby(["unit_id", "unit_name", "district_code"], as_index=False)
        .agg(
            lianjia_2019_transaction_count=("lianjia_2019_unit_price", "size"),
            lianjia_2019_community_count=("小区", "nunique"),
            lianjia_2019_price_mean=("lianjia_2019_unit_price", "mean"),
            lianjia_2019_price_median=("lianjia_2019_unit_price", "median"),
            lianjia_2019_price_min=("lianjia_2019_unit_price", "min"),
            lianjia_2019_price_max=("lianjia_2019_unit_price", "max"),
        )
    )
    for col in [
        "lianjia_2019_price_mean",
        "lianjia_2019_price_median",
        "lianjia_2019_price_min",
        "lianjia_2019_price_max",
    ]:
        agg[col] = agg[col].round(2)
    agg["lianjia_2019_price_rank_pct"] = add_rank_pct(agg["lianjia_2019_price_median"]).round(6)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    agg_path = OUTPUT_DIR / "unit_house_price_2019_lianjia.csv"
    agg.to_csv(agg_path, index=False, encoding="utf-8-sig")

    return agg, {
        "rows": raw_rows,
        "filtered_rows": len(df),
        "encoding": "utf-8-sig",
        "points_with_unit": int(joined["unit_id"].notna().sum()),
        "points_without_unit": int(joined["unit_id"].isna().sum()),
        "unit_rows_with_house_price": len(agg),
        "detailed_path": str(detailed_path),
        "agg_path": str(agg_path),
    }


def build_fused_house_price(house_2025: pd.DataFrame, house_2019: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    h25 = house_2025.copy()
    h25["house_price_2025_rank_pct"] = add_rank_pct(h25["house_price_median"]).round(6)
    h25 = h25.rename(
        columns={
            "house_price_community_count": "anjuke_2025_community_count",
            "house_price_mean": "anjuke_2025_price_mean",
            "house_price_median": "anjuke_2025_price_median",
            "house_price_min": "anjuke_2025_price_min",
            "house_price_max": "anjuke_2025_price_max",
        }
    )
    h25_cols = [
        "unit_id",
        "unit_name",
        "district_code",
        "anjuke_2025_community_count",
        "anjuke_2025_price_mean",
        "anjuke_2025_price_median",
        "anjuke_2025_price_min",
        "anjuke_2025_price_max",
        "house_price_2025_rank_pct",
    ]
    h19_cols = [
        "unit_id",
        "lianjia_2019_transaction_count",
        "lianjia_2019_community_count",
        "lianjia_2019_price_mean",
        "lianjia_2019_price_median",
        "lianjia_2019_price_min",
        "lianjia_2019_price_max",
        "lianjia_2019_price_rank_pct",
    ]
    merged = h25[h25_cols].merge(house_2019[h19_cols], on="unit_id", how="outer")

    unit_names = pd.concat(
        [
            house_2025[["unit_id", "unit_name", "district_code"]],
            house_2019[["unit_id", "unit_name", "district_code"]],
        ],
        ignore_index=True,
    ).drop_duplicates("unit_id")
    merged = merged.drop(columns=["unit_name", "district_code"]).merge(unit_names, on="unit_id", how="left")

    common = merged.dropna(subset=["anjuke_2025_price_median", "lianjia_2019_price_median"]).copy()
    common = common[(common["anjuke_2025_price_median"] > 0) & (common["lianjia_2019_price_median"] > 0)]
    scale_factor = float((common["anjuke_2025_price_median"] / common["lianjia_2019_price_median"]).median())

    merged["lianjia_2019_scaled_to_2025_median"] = (
        merged["lianjia_2019_price_median"] * scale_factor
    ).round(2)
    merged["house_price_2025_equivalent"] = merged["anjuke_2025_price_median"].combine_first(
        merged["lianjia_2019_scaled_to_2025_median"]
    )
    merged["house_price_data_source"] = "missing"
    has25 = merged["anjuke_2025_price_median"].notna()
    has19 = merged["lianjia_2019_price_median"].notna()
    merged.loc[has25 & has19, "house_price_data_source"] = "2025_and_2019"
    merged.loc[has25 & ~has19, "house_price_data_source"] = "2025_only"
    merged.loc[~has25 & has19, "house_price_data_source"] = "2019_scaled_only"

    merged["house_price_spatial_rank_fused"] = pd.NA
    both = has25 & has19
    only25 = has25 & ~has19
    only19 = ~has25 & has19
    merged.loc[both, "house_price_spatial_rank_fused"] = (
        0.7 * merged.loc[both, "house_price_2025_rank_pct"]
        + 0.3 * merged.loc[both, "lianjia_2019_price_rank_pct"]
    )
    merged.loc[only25, "house_price_spatial_rank_fused"] = merged.loc[only25, "house_price_2025_rank_pct"]
    merged.loc[only19, "house_price_spatial_rank_fused"] = merged.loc[only19, "lianjia_2019_price_rank_pct"]
    merged["house_price_spatial_rank_fused"] = pd.to_numeric(
        merged["house_price_spatial_rank_fused"], errors="coerce"
    ).round(6)

    output_cols = [
        "unit_id",
        "unit_name",
        "district_code",
        "house_price_data_source",
        "house_price_2025_equivalent",
        "house_price_spatial_rank_fused",
        "anjuke_2025_community_count",
        "anjuke_2025_price_mean",
        "anjuke_2025_price_median",
        "house_price_2025_rank_pct",
        "lianjia_2019_transaction_count",
        "lianjia_2019_community_count",
        "lianjia_2019_price_mean",
        "lianjia_2019_price_median",
        "lianjia_2019_price_rank_pct",
        "lianjia_2019_scaled_to_2025_median",
    ]
    merged = merged[output_cols].sort_values(["district_code", "unit_id"])
    out = OUTPUT_DIR / "unit_house_price_fused.csv"
    merged.to_csv(out, index=False, encoding="utf-8-sig")

    return merged, {
        "rows": len(merged),
        "common_units": len(common),
        "scale_factor_2019_to_2025": round(scale_factor, 6),
        "source_counts": merged["house_price_data_source"].value_counts(dropna=False).to_dict(),
        "output_path": str(out),
    }


def prepare_origin_sources(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Prepare residential boundaries and both housing sources.")
    parser.parse_args(argv)
    units, unit_summary = prepare_unit_boundary()
    house_2025, house_2025_summary = prepare_house_price_2025(units)
    house_2019, house_2019_summary = prepare_lianjia_2019(units)
    _, fused_summary = build_fused_house_price(house_2025, house_2019)
    print("Prepared unit boundary:", unit_summary["clean_path"])
    print("Prepared 2025 house price details:", house_2025_summary["detailed_path"])
    print("Prepared 2025 unit house price:", house_2025_summary["agg_path"])
    print("Prepared 2019 Lianjia details:", house_2019_summary["detailed_path"])
    print("Prepared 2019 unit house price:", house_2019_summary["agg_path"])
    print("Prepared fused unit house price:", fused_summary["output_path"])
    print("2019-to-2025 scale factor:", fused_summary["scale_factor_2019_to_2025"])


# Unit-level model attributes

POP_RASTERS = {
    "unit_pop_total": "population_total_pop.tif",
    "unit_age0_14_total": "population_age0_14.tif",
    "unit_age15_59_total": "population_age15_59.tif",
    "unit_age60_64_total": "population_age60_64.tif",
    "unit_age65above_total": "population_age65above.tif",
}


def _parse_build_origin_attributes_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build unit_model_features.csv.")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--unit-boundary", type=Path, default=None)
    parser.add_argument("--house-price", type=Path, default=None)
    parser.add_argument("--population-dir", type=Path, default=None)
    parser.add_argument("--population-count-dir", type=Path, default=None)
    parser.add_argument("--lulc-raster", type=Path, default=None)
    parser.add_argument("--poi-file", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--metric-epsg", type=int, default=METRIC_EPSG)
    parser.add_argument("--rebuild-population-counts", action="store_true")
    parser.add_argument("--skip-population", action="store_true")
    parser.add_argument("--skip-lulc", action="store_true")
    parser.add_argument("--skip-poi", action="store_true")
    return parser.parse_args(argv)


def _resolve_build_origin_attributes_paths(args: argparse.Namespace) -> argparse.Namespace:
    args.unit_boundary = args.unit_boundary or args.base_dir / "external_data" / "unit_boundary" / "beijing_village_units_wgs84.gpkg"
    args.house_price = args.house_price or args.base_dir / "outputs" / "unit_house_price_fused.csv"
    args.population_dir = args.population_dir or args.base_dir / "external_data" / "population" / "age_stratified_population_100m"
    args.population_count_dir = args.population_count_dir or args.base_dir / "external_data" / "population" / "aspect_population_counts"
    args.lulc_raster = args.lulc_raster or args.base_dir / "external_data" / "lulc" / "esri_lulc_beijing_2025.tif"
    args.poi_file = args.poi_file or args.base_dir / "external_data" / "poi" / "POI_WGS84_20251215_beijing_poi.csv"
    args.output = args.output or args.base_dir / "outputs" / "unit_model_features.csv"
    return args


def load_units(args: argparse.Namespace) -> gpd.GeoDataFrame:
    units = gpd.read_file(args.unit_boundary)
    units["unit_id"] = clean_string_series(units["unit_id"])
    units["unit_name"] = clean_string_series(units["unit_name"])
    units["district_code"] = clean_string_series(units["district_code"])
    units_metric = units.to_crs(epsg=args.metric_epsg)
    units["unit_area_m2"] = units_metric.geometry.area
    centroids = units_metric.geometry.centroid.to_crs(epsg=4326)
    units["unit_centroid_lon"] = centroids.x
    units["unit_centroid_lat"] = centroids.y
    keep = ["unit_id", "unit_name", "district_code", "unit_area_m2", "unit_centroid_lon", "unit_centroid_lat", "geometry"]
    return units[keep].copy()


def add_house_price(features: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if not args.house_price.exists():
        features["house_price_data_source"] = "missing"
        return features
    house = pd.read_csv(args.house_price, dtype={"unit_id": "string"}, encoding="utf-8-sig")
    keep = [
        "unit_id",
        "house_price_data_source",
        "house_price_2025_equivalent",
        "house_price_spatial_rank_fused",
        "anjuke_2025_community_count",
        "anjuke_2025_price_mean",
        "anjuke_2025_price_median",
        "lianjia_2019_transaction_count",
        "lianjia_2019_price_median",
        "lianjia_2019_scaled_to_2025_median",
    ]
    return features.merge(house[[c for c in keep if c in house.columns]], on="unit_id", how="left")


def density_mean_col(total_col: str) -> str:
    if total_col == "unit_pop_total":
        return "unit_pop_density_persons_per_ha_mean"
    return total_col.replace("_total", "_density_persons_per_ha_mean")


def add_population(features: pd.DataFrame, units: gpd.GeoDataFrame, args: argparse.Namespace) -> pd.DataFrame:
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
        print(f"Zonal stats population count: {count_raster.name}", flush=True)
        count_stats = zonal_stats(
            units.geometry,
            count_raster.as_posix(),
            stats=["sum"],
            nodata=-9999.0,
            all_touched=True,
        )
        density_stats = zonal_stats(
            units.geometry,
            density_raster.as_posix(),
            stats=["mean"],
            nodata=None,
            all_touched=True,
        )
        features[out_col] = [s.get("sum", np.nan) for s in count_stats]
        features[density_mean_col(out_col)] = [s.get("mean", np.nan) for s in density_stats]
    age_total_cols = ["unit_age0_14_total", "unit_age15_59_total", "unit_age60_64_total", "unit_age65above_total"]
    if "unit_pop_total" in features.columns:
        features["unit_pop_total_direct_estimate"] = features["unit_pop_total"]
    if all(col in features.columns for col in age_total_cols):
        features["unit_pop_total"] = features[age_total_cols].sum(axis=1, min_count=len(age_total_cols))
        features["unit_pop_total_method"] = "sum_of_age_groups"
    if "unit_pop_total" in features.columns:
        features["unit_population_unit"] = "persons"
        features["unit_population_source_unit"] = "ASPECT density persons_per_hectare converted to pixel people counts"
    total = features.get("unit_pop_total")
    if total is not None:
        for col in age_total_cols:
            if col in features.columns:
                features[col.replace("_total", "_ratio")] = np.where(total > 0, features[col] / total, np.nan)
    return features


def add_lulc(features: pd.DataFrame, units: gpd.GeoDataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if args.skip_lulc or not args.lulc_raster.exists():
        return features
    print(f"Zonal stats LULC: {args.lulc_raster}", flush=True)
    stats = zonal_stats(units.geometry, args.lulc_raster.as_posix(), categorical=True, nodata=0, all_touched=False)
    with rasterio.open(args.lulc_raster) as src:
        pixel_areas_m2 = [
            pixel_area_m2_at_latitude(src, geom.representative_point().y)
            for geom in units.geometry
        ]
    rows = []
    for stat, pixel_area_m2 in zip(stats, pixel_areas_m2):
        total = sum(stat.get(code, 0) for code in LULC_CLASSES)
        row = {"unit_lulc_pixel_count": total}
        row["unit_lulc_pixel_area_m2_at_unit"] = pixel_area_m2
        for code, name in LULC_CLASSES.items():
            count = stat.get(code, 0)
            row[f"unit_lulc_{name}_pixel_count"] = count
            row[f"unit_lulc_{name}_m2"] = count * pixel_area_m2
            row[f"unit_lulc_{name}_ratio"] = count / total if total else np.nan
        if total:
            main_code = max(LULC_CLASSES, key=lambda c: stat.get(c, 0))
            row["unit_main_lulc"] = LULC_CLASSES[main_code]
            row["unit_main_lulc_encoded"] = main_code
            row["unit_main_lulc_ratio"] = stat.get(main_code, 0) / total
        else:
            row["unit_main_lulc"] = ""
            row["unit_main_lulc_encoded"] = np.nan
            row["unit_main_lulc_ratio"] = np.nan
        rows.append(row)
    return pd.concat([features.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def add_poi(features: pd.DataFrame, units: gpd.GeoDataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if args.skip_poi or not args.poi_file.exists():
        return features
    print(f"Loading POI: {args.poi_file}", flush=True)
    usecols = ["longitude", "latitude", "std_tag", "di_tag", "ext_tag"]
    poi = pd.read_csv(args.poi_file, usecols=usecols, encoding="utf-8-sig")
    poi["longitude"] = pd.to_numeric(poi["longitude"], errors="coerce")
    poi["latitude"] = pd.to_numeric(poi["latitude"], errors="coerce")
    poi = poi.dropna(subset=["longitude", "latitude"]).copy()
    poi = poi[(poi["longitude"].between(115, 118)) & (poi["latitude"].between(39, 42))].copy()
    poi["poi_category"] = poi["std_tag"].fillna(poi["di_tag"]).fillna(poi["ext_tag"]).map(classify_poi_category)
    poi_gdf = gpd.GeoDataFrame(
        poi[["poi_category", "std_tag", "di_tag", "ext_tag"]],
        geometry=[Point(xy) for xy in zip(poi["longitude"], poi["latitude"])],
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(poi_gdf, units[["unit_id", "geometry"]], how="inner", predicate="within")
    if joined.empty:
        features["unit_total_poi_count"] = 0
        features["unit_poi_mix"] = 0.0
        return features
    counts = joined.groupby(["unit_id", "poi_category"], dropna=False).size().reset_index(name="count")
    wide = counts.pivot_table(index="unit_id", columns="poi_category", values="count", fill_value=0, aggfunc="sum")
    wide.columns = [f"unit_poi_{c}_count" for c in wide.columns]
    wide["unit_total_poi_count"] = wide.sum(axis=1)
    wide["unit_poi_mix"] = counts.groupby("unit_id")["count"].apply(poi_mix_entropy)
    traffic_text = joined[["std_tag", "di_tag", "ext_tag"]].astype("string").fillna("").agg(" ".join, axis=1)
    joined["is_bus_station"] = traffic_text.str.contains("公交", regex=False)
    joined["is_metro_station"] = traffic_text.str.contains("地铁|轨道", regex=True)
    transport = joined.groupby("unit_id").agg(
        unit_bus_stations_count=("is_bus_station", "sum"),
        unit_metro_stations_count=("is_metro_station", "sum"),
    )
    wide = wide.join(transport, how="left").fillna(0).reset_index()
    out = features.merge(wide, on="unit_id", how="left")
    poi_cols = [c for c in out.columns if c.startswith("unit_poi_") or c in {"unit_total_poi_count", "unit_bus_stations_count", "unit_metro_stations_count"}]
    out[poi_cols] = out[poi_cols].fillna(0)
    out["unit_poi_density_per_km2"] = np.where(out["unit_area_m2"] > 0, out["unit_total_poi_count"] / (out["unit_area_m2"] / 1_000_000), np.nan)
    return out


def build_origin_attributes(argv=None) -> None:
    args = _resolve_build_origin_attributes_paths(_parse_build_origin_attributes_args(argv))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    units = load_units(args)
    features = pd.DataFrame(units.drop(columns=["geometry"]))
    features = add_house_price(features, args)
    features = add_population(features, units, args)
    features = add_lulc(features, units, args)
    features = add_poi(features, units, args)
    features.to_csv(args.output, index=False, encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)
    print(f"Rows: {len(features):,}; columns: {len(features.columns):,}", flush=True)
