"""Project the seven normalized records and generate their field dictionary."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from _common import BASE_DIR


# Normalized release records

LANDCOVER_CLASSES = [
    "water",
    "trees",
    "flooded_vegetation",
    "crops",
    "built_area",
    "bare_ground",
    "snow_ice",
    "clouds",
    "rangeland",
]

FACT_FIELDS = {
    "date": "date",
    "unit_id": "unit_id",
    "park_seq": "park_id",
    "daily_flow_count": "daily_visit_flow",
}

DISTANCE_FIELDS = {
    "unit_id": "unit_id",
    "park_seq": "park_id",
    "euclidean_centroid_distance_km": "centroid_to_centroid_distance_km",
    "euclidean_boundary_distance_km": "origin_centroid_to_park_polygon_distance_km",
    "osm_network_distance_km": "osm_route_distance_km",
    "osm_network_type": "osm_routing_network",
}

UNIT_FIELDS = {
    "unit_id": "unit_id",
    "unit_name": "unit_name",
    "district_code": "unit_district_code",
    "unit_area_m2": "unit_area_m2",
    "unit_centroid_lon": "unit_centroid_lon",
    "unit_centroid_lat": "unit_centroid_lat",
    "unit_pop_total": "unit_population",
    "unit_age0_14_total": "unit_population_age_0_14",
    "unit_age15_59_total": "unit_population_age_15_59",
    "unit_age60_64_total": "unit_population_age_60_64",
    "unit_age65above_total": "unit_population_age_65_plus",
    "unit_total_poi_count": "unit_poi_count",
    "unit_bus_stations_count": "unit_bus_related_poi_count",
    "unit_metro_stations_count": "unit_metro_rail_related_poi_count",
    "house_price_2025_equivalent": "unit_housing_price_anjuke2025_scale_yuan_m2",
    "house_price_spatial_rank_fused": "unit_housing_price_rank",
    "house_price_data_source": "unit_housing_price_source",
}
UNIT_FIELDS.update(
    {f"unit_lulc_{name}_m2": f"unit_landcover_{name}_m2" for name in LANDCOVER_CLASSES}
)

PARK_FIELDS = {
    "park_seq": "park_id",
    "park_name": "park_name",
    "district": "park_jurisdiction",
    "park_type": "park_type",
    "park_level": "park_level",
    "address": "park_address",
    "park_area_m2_calc": "park_area_m2",
    "park_centroid_lon_calc": "park_centroid_lon",
    "park_centroid_lat_calc": "park_centroid_lat",
    "park_poi_inside_total_count": "park_poi_count_inside",
    "park_poi_500m_total_count": "park_poi_count_within_500m",
    "park_bus_stations_500m": "park_bus_related_poi_count_within_500m",
    "park_metro_stations_500m": "park_metro_rail_related_poi_count_within_500m",
    "park_house_price_mean": "park_housing_price_mean_within_1250m_yuan_m2",
    "park_house_count": "park_housing_sample_count_within_1250m",
}
PARK_FIELDS.update(
    {f"park_lulc_{name}_m2": f"park_landcover_{name}_m2" for name in LANDCOVER_CLASSES}
)

WEATHER_FIELDS = {
    "park_seq": "park_id",
    "date": "date",
    "weather_weather_code": "weather_code",
    "weather_temperature_2m_mean": "temperature_mean_c",
    "weather_apparent_temperature_mean": "apparent_temperature_mean_c",
    "weather_precipitation_sum": "precipitation_sum_mm",
    "weather_snowfall_sum": "snowfall_sum_cm",
    "weather_wind_speed_10m_max": "wind_speed_max_kmh",
    "weather_shortwave_radiation_sum": "shortwave_radiation_sum_mj_m2",
    "weather_relative_humidity_2m_mean": "relative_humidity_mean_pct",
    "weather_cloud_cover_mean": "cloud_cover_mean_pct",
}


def _parse_build_normalized_release_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Validate the normalized release inputs. Pass --write to materialize the seven records.'
    )
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--write", action="store_true", help="Materialize all release files, including large Parquet tables.")
    return parser.parse_args(argv)


def require_columns(path: Path, available: set[str], required: set[str]) -> None:
    missing = sorted(required - available)
    if missing:
        raise ValueError(f"{path} is missing required fields: {missing}")


def csv_columns(path: Path) -> set[str]:
    return set(pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns)


def project_csv(path: Path, mapping: dict[str, str]) -> pd.DataFrame:
    require_columns(path, csv_columns(path), set(mapping))
    id_types = {name: "string" for name in ("unit_id", "district_code") if name in mapping}
    frame = pd.read_csv(path, usecols=list(mapping), dtype=id_types, encoding="utf-8-sig")
    return frame.rename(columns=mapping)


def cast_nullable_integer_counts(frame: pd.DataFrame, fields: list[str]) -> None:
    """Cast count fields only after confirming every non-null value is integral."""
    for field in fields:
        values = pd.to_numeric(frame[field], errors="raise")
        observed = values.dropna()
        if ((observed - observed.round()).abs() > 1e-9).any():
            raise ValueError(f"Non-integral values found in count field: {field}")
        frame[field] = values.round().astype("Int64")


def build_calendar(path: Path) -> pd.DataFrame:
    required = {"date", "date_type", "is_adjusted_workday", "holiday_name"}
    require_columns(path, csv_columns(path), required)
    frame = pd.read_csv(path, usecols=list(required), encoding="utf-8-sig")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    mapping = {
        "workday": "regular_workday",
        "rest_day": "rest_day",
        "holiday": "public_holiday",
        "spring_festival": "spring_festival",
    }
    frame["calendar_day_type"] = frame["date_type"].map(mapping)
    adjusted = frame["is_adjusted_workday"].fillna(False).astype(bool)
    frame.loc[adjusted, "calendar_day_type"] = "adjusted_workday"
    if frame["calendar_day_type"].isna().any():
        unknown = sorted(frame.loc[frame["calendar_day_type"].isna(), "date_type"].astype(str).unique())
        raise ValueError(f"Unknown date_type values: {unknown}")
    out = pd.DataFrame(
        {
            "date": frame["date"].dt.strftime("%Y-%m-%d"),
            "iso_weekday": frame["date"].dt.isocalendar().day.astype(int),
            "calendar_day_type": frame["calendar_day_type"],
            "holiday_name": frame["holiday_name"],
        }
    )
    if len(out) != 400 or out["date"].nunique() != 400:
        raise ValueError(f"Expected 400 unique calendar dates, got {len(out)} rows and {out['date'].nunique()} dates")
    return out.sort_values("date")


def parquet_meta(path: Path, required: set[str]) -> dict[str, object]:
    parquet = pq.ParquetFile(path)
    fields = set(parquet.schema.names)
    require_columns(path, fields, required)
    return {"rows": parquet.metadata.num_rows, "columns": parquet.metadata.num_columns}


def write_projected_parquet(
    source: Path,
    target: Path,
    mapping: dict[str, str],
    batch_size: int = 1_000_000,
) -> None:
    """Stream selected columns to a renamed Zstandard-compressed Parquet file."""
    parquet = pq.ParquetFile(source)
    require_columns(source, set(parquet.schema.names), set(mapping))
    writer: pq.ParquetWriter | None = None
    try:
        for batch in parquet.iter_batches(columns=list(mapping), batch_size=batch_size):
            table = pa.Table.from_batches([batch]).rename_columns(
                [mapping[name] for name in batch.schema.names]
            )
            if writer is None:
                writer = pq.ParquetWriter(target, table.schema, compression="zstd")
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()


def write_large_parquets(base_dir: Path, output_dir: Path) -> None:
    write_projected_parquet(
        base_dir / "outputs" / "model_fact_unit_to_park_daily.parquet",
        output_dir / "daily_unit_park_visits.parquet",
        FACT_FIELDS,
    )
    write_projected_parquet(
        base_dir / "outputs" / "unit_park_od_distance.parquet",
        output_dir / "unit_park_distances.parquet",
        DISTANCE_FIELDS,
    )


def build_normalized_release(argv=None) -> None:
    args = _parse_build_normalized_release_args(argv)
    base_dir = args.base_dir.resolve()
    output_dir = (args.output_dir or base_dir / "outputs" / "release_v12").resolve()

    paths = {
        "fact": base_dir / "outputs" / "model_fact_unit_to_park_daily.parquet",
        "units": base_dir / "outputs" / "unit_model_features.csv",
        "parks": base_dir / "outputs" / "park_model_features.csv",
        "distances": base_dir / "outputs" / "unit_park_od_distance.parquet",
        "calendar": base_dir / "outputs" / "date_features.csv",
        "weather": base_dir / "outputs" / "weather" / "park_weather_daily.csv",
        "official": base_dir / "analysis" / "outputs" / "final_paper" / "tables" / "final_fig05_official_validation_selected_records.csv",
    }
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing {name} source: {path}")

    fact_meta = parquet_meta(paths["fact"], set(FACT_FIELDS))
    distance_meta = parquet_meta(
        paths["distances"],
        set(DISTANCE_FIELDS),
    )
    units = project_csv(paths["units"], UNIT_FIELDS)
    # The fact and distance Parquet files store unit_id as a string.  Preserve
    # that key type in the entity table rather than relying on implicit casts.
    units["unit_id"] = units["unit_id"].astype("string")
    units["unit_district_code"] = units["unit_district_code"].astype("string")
    units["unit_housing_price_source"] = units["unit_housing_price_source"].replace(
        {
            "2025_and_2019": "anjuke_2025_and_lianjia_2019",
            "2025_only": "anjuke_2025_only",
            "2019_scaled_only": "lianjia_2019_scaled_only",
        }
    )
    parks = project_csv(paths["parks"], PARK_FIELDS)
    cast_nullable_integer_counts(units, [
        "unit_poi_count",
        "unit_bus_related_poi_count",
        "unit_metro_rail_related_poi_count",
    ])
    cast_nullable_integer_counts(parks, [
        "park_poi_count_inside",
        "park_poi_count_within_500m",
        "park_bus_related_poi_count_within_500m",
        "park_metro_rail_related_poi_count_within_500m",
        "park_housing_sample_count_within_1250m",
    ])
    calendar = build_calendar(paths["calendar"])
    weather = project_csv(paths["weather"], WEATHER_FIELDS)
    weather["date"] = pd.to_datetime(weather["date"], errors="raise").dt.date
    official_rows = sum(1 for _ in paths["official"].open(encoding="utf-8-sig")) - 1

    manifest = {
        "daily_unit_park_visits.parquet": {"rows": fact_meta["rows"], "columns": 4},
        "residential_units.csv": {"rows": len(units), "columns": len(units.columns)},
        "parks.csv": {"rows": len(parks), "columns": len(parks.columns)},
        "unit_park_distances.parquet": {"rows": distance_meta["rows"], "columns": 6},
        "calendar.csv": {
            "rows": len(calendar),
            "columns": len(calendar.columns),
            "day_type_counts": calendar["calendar_day_type"].value_counts().sort_index().to_dict(),
        },
        "park_daily_weather.parquet": {"rows": len(weather), "columns": len(weather.columns)},
        "official_visitation_validation.csv": {
            "rows": official_rows,
            "columns": len(csv_columns(paths["official"])),
        },
    }
    print(json.dumps(manifest, ensure_ascii=False, indent=2))

    if not args.write:
        print("Validation complete. Re-run with --write to materialize the release layer.")
        return

    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing release directory: {output_dir}")
    staging_dir = output_dir.with_name(f".{output_dir.name}.staging")
    if staging_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing staging directory: {staging_dir}")
    staging_dir.mkdir(parents=True)
    units.to_csv(staging_dir / "residential_units.csv", index=False, encoding="utf-8")
    parks.to_csv(staging_dir / "parks.csv", index=False, encoding="utf-8")
    calendar.to_csv(staging_dir / "calendar.csv", index=False, encoding="utf-8")
    weather.to_parquet(staging_dir / "park_daily_weather.parquet", index=False, compression="zstd")
    shutil.copy2(paths["official"], staging_dir / "official_visitation_validation.csv")
    write_large_parquets(base_dir, staging_dir)
    (staging_dir / "release_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    staging_dir.rename(output_dir)
    print(f"Wrote compact release layer to {output_dir}")


# Release field dictionary

def _parse_write_data_dictionary_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Generate the one-field-per-row v12 Scientific Data release dictionary.'
    )
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    return parser.parse_args(argv)


LABELS = {
    "date": "Date",
    "unit_id": "Residential-unit identifier",
    "park_id": "Park identifier",
    "daily_visit_flow": "Daily visitation flow",
    "unit_name": "Residential-unit name",
    "unit_district_code": "Residential-unit district code",
    "unit_area_m2": "Residential-unit area",
    "unit_centroid_lon": "Residential-unit centroid longitude",
    "unit_centroid_lat": "Residential-unit centroid latitude",
    "unit_population": "Residential population",
    "unit_population_age_0_14": "Population aged 0–14",
    "unit_population_age_15_59": "Population aged 15–59",
    "unit_population_age_60_64": "Population aged 60–64",
    "unit_population_age_65_plus": "Population aged 65 and above",
    "unit_poi_count": "Residential-unit POI count",
    "unit_bus_related_poi_count": "Residential-unit bus-related POI count",
    "unit_metro_rail_related_poi_count": "Residential-unit metro/rail-related POI count",
    "unit_housing_price_anjuke2025_scale_yuan_m2": "Anjuke-2025-reference-scale fused housing price",
    "unit_housing_price_rank": "Fused housing-price spatial rank",
    "unit_housing_price_source": "Housing-price source category",
    "park_name": "Park name",
    "park_jurisdiction": "Park administrative or management grouping",
    "park_type": "Park type",
    "park_level": "Park level",
    "park_address": "Park address",
    "park_area_m2": "Park area",
    "park_centroid_lon": "Park centroid longitude",
    "park_centroid_lat": "Park centroid latitude",
    "park_poi_count_inside": "POI count inside the park",
    "park_poi_count_within_500m": "POI count within 500 m of the park",
    "park_bus_related_poi_count_within_500m": "Bus-related POI count within 500 m of the park",
    "park_metro_rail_related_poi_count_within_500m": "Metro/rail-related POI count within 500 m of the park",
    "park_housing_price_mean_within_1250m_yuan_m2": "Mean housing price within 1.25 km of the park",
    "park_housing_sample_count_within_1250m": "Housing-price sample count within 1.25 km of the park",
    "centroid_to_centroid_distance_km": "Centroid-to-centroid distance",
    "origin_centroid_to_park_polygon_distance_km": "Origin-centroid-to-park-polygon distance",
    "osm_route_distance_km": "OSM route distance",
    "osm_routing_network": "OSM routing network",
    "iso_weekday": "ISO weekday",
    "calendar_day_type": "Calendar day type",
    "holiday_name": "Holiday name",
    "weather_code": "Daily weather code",
    "temperature_mean_c": "Mean air temperature",
    "apparent_temperature_mean_c": "Mean apparent temperature",
    "precipitation_sum_mm": "Total precipitation",
    "snowfall_sum_cm": "Total snowfall",
    "wind_speed_max_kmh": "Maximum wind speed",
    "shortwave_radiation_sum_mj_m2": "Shortwave radiation",
    "relative_humidity_mean_pct": "Mean relative humidity",
    "cloud_cover_mean_pct": "Mean cloud cover",
}


DEFINITIONS = {
    "daily_visit_flow": "Positive flow after destination and origin spatial allocation; fractional values preserve allocation weights.",
    "unit_housing_price_anjuke2025_scale_yuan_m2": "2025 Anjuke unit median where available; otherwise the 2019 Lianjia unit median multiplied by the 1,585-common-unit median ratio 0.908805.",
    "unit_housing_price_rank": "For dual-source units, 0.7 times the 2025 percentile rank plus 0.3 times the 2019 percentile rank; otherwise the available-source rank.",
    "unit_housing_price_source": "Identifies dual-source, 2025-only, or scaled-2019-only support for the fused value.",
    "park_jurisdiction": "Source grouping that contains administrative districts and the municipal park management centre.",
    "park_poi_count_within_500m": "Count in the park polygon and its outward 500-m buffer, rather than a separate annulus.",
    "park_bus_related_poi_count_within_500m": "Keyword-tag bus-related POIs in the park polygon and its outward 500-m buffer.",
    "park_metro_rail_related_poi_count_within_500m": "Keyword-tag metro/rail-related POIs in the park polygon and its outward 500-m buffer.",
    "park_housing_price_mean_within_1250m_yuan_m2": "Mean of 2025 Anjuke community-price points in the park polygon and its outward 1,250-m buffer.",
    "park_housing_sample_count_within_1250m": "Number of 2025 Anjuke points supporting the nearby park housing-price mean.",
    "centroid_to_centroid_distance_km": "Straight-line distance from the residential-unit centroid to the park centroid.",
    "origin_centroid_to_park_polygon_distance_km": "Point-to-polygon distance; zero when the residential-unit centroid lies within the park polygon.",
    "osm_route_distance_km": "Shortest-path length on the selected OSM walk or drive network.",
    "osm_routing_network": "Walk when centroid distance is below 1.5 km; drive otherwise; retained as routing provenance.",
    "calendar_day_type": "Mutually exclusive Beijing calendar classification for the 400-day observation window.",
    "weather_code": "Open-Meteo/WMO daily weather code at the park's assigned 0.1-degree request grid.",
}


OFFICIAL_DEFINITIONS = {
    "时间段": "Original readable time-window label.",
    "具体时间段": "Original detailed event-window text.",
    "统计口径": "Published statistical scope of the official value.",
    "对象/公园": "Citywide group, municipal group, or named park.",
    "数据": "Original published numeric text.",
    "来源": "Official source organisation or page title.",
    "来源网址": "URL supporting the official record.",
    "validation_level": "Matched validation level.",
    "count_unit_inferred_10k": "Whether the source value was interpreted in units of ten thousand visits.",
    "official_visits": "Official visitation total after unit harmonisation.",
    "start_date": "Start date of the matched event window.",
    "end_date": "End date of the matched event window.",
    "days": "Number of included dates.",
    "period_family": "Comparable event family.",
    "event_label": "Reader-facing event label.",
    "level_label": "Reader-facing statistical-level label.",
    "match_status": "Official-to-OD matching status.",
    "matched_od_scope": "OD aggregation used for the comparison.",
    "od_visits": "Aggregated OD flow in the matched event window.",
    "coverage_days": "OD dates contributing to the matched window.",
    "od_to_official": "Ratio of OD flow to official visitation.",
    "official_index_within_level": "Official value divided by its within-level median.",
    "od_index_within_level": "OD value divided by its within-level median.",
    "level_median_penetration": "Median OD-to-official ratio within the validation level.",
    "calibrated_official_visits": "Official visits multiplied by the within-level median ratio.",
    "abs_pct_error_after_level_calibration": "Absolute sample-internal percentage deviation after level scaling.",
    "selected_validation_group": "Final group used in Table 5.",
    "group_median_penetration": "Median OD-to-official ratio in the final validation group.",
    "group_calibrated_official_visits": "Official visits multiplied by the final-group median ratio.",
    "abs_pct_error_after_group_calibration": "Absolute sample-internal percentage deviation after final-group scaling.",
}


# The validation audit deliberately preserves seven source-facing Chinese
# columns alongside normalized comparison fields. Their storage types and
# units are explicit here rather than inferred from provenance.
OFFICIAL_TYPE_UNITS = {
    "时间段": ("string", "none"),
    "具体时间段": ("string", "none"),
    "统计口径": ("string", "none"),
    "对象/公园": ("string", "none"),
    "数据": ("string", "none"),
    "来源": ("string", "none"),
    "来源网址": ("string", "none"),
    "validation_level": ("category", "none"),
    "count_unit_inferred_10k": ("boolean", "none"),
    "official_visits": ("double", "visits"),
    "start_date": ("date", "YYYY-MM-DD"),
    "end_date": ("date", "YYYY-MM-DD"),
    "days": ("integer", "days"),
    "period_family": ("category", "none"),
    "event_label": ("string", "none"),
    "level_label": ("category", "none"),
    "match_status": ("category", "none"),
    "matched_od_scope": ("string", "none"),
    "od_visits": ("double", "allocated-flow unit"),
    "coverage_days": ("integer", "days"),
    "od_to_official": ("double", "ratio"),
    "official_index_within_level": ("double", "within-level median = 1"),
    "od_index_within_level": ("double", "within-level median = 1"),
    "level_median_penetration": ("double", "ratio"),
    "calibrated_official_visits": ("double", "allocated-flow unit"),
    "abs_pct_error_after_level_calibration": ("double", "proportion (0-1)"),
    "selected_validation_group": ("category", "none"),
    "group_median_penetration": ("double", "ratio"),
    "group_calibrated_official_visits": ("double", "allocated-flow unit"),
    "abs_pct_error_after_group_calibration": ("double", "proportion (0-1)"),
}


def field_type_unit(field: str) -> tuple[str, str]:
    if field == "date" or field.endswith("_date"):
        return "date", "YYYY-MM-DD"
    if field in {"unit_id", "unit_name", "unit_district_code", "park_name", "park_jurisdiction", "park_type", "park_level", "park_address", "holiday_name", "osm_routing_network", "unit_housing_price_source"}:
        return "string/category", "none"
    if field == "park_id" or field == "weather_code" or field == "iso_weekday" or field.endswith("_count") or "_count_" in field:
        return "integer", "count" if "count" in field else "none"
    if field.endswith("_lon") or field.endswith("_lat"):
        return "double", "decimal degrees"
    if field.endswith("_mj_m2"):
        return "double", "MJ/m2"
    if field.endswith("_m2") and "yuan" not in field:
        return "double", "m2"
    if "population" in field and "rank" not in field:
        return "double", "persons"
    if field.endswith("_yuan_m2"):
        return "double", "CNY/m2"
    if field.endswith("_rank"):
        return "double", "0-1"
    if field.endswith("_km"):
        return "double", "km"
    if field.endswith("_c"):
        return "double", "deg C"
    if field.endswith("_mm"):
        return "double", "mm"
    if field.endswith("_cm"):
        return "double", "cm"
    if field.endswith("_kmh"):
        return "double", "km/h"
    if field.endswith("_pct"):
        return "double", "percent"
    if field == "daily_visit_flow":
        return "double", "allocated-flow unit"
    if field == "calendar_day_type":
        return "category", "none"
    raise ValueError(f"Field lacks an explicit type/unit rule: {field}")


def official_field_type_unit(field: str) -> tuple[str, str]:
    try:
        return OFFICIAL_TYPE_UNITS[field]
    except KeyError as exc:
        raise ValueError(f"Official-validation field lacks an explicit type/unit: {field}") from exc


def default_definition(field: str) -> str:
    if "_landcover_" in field:
        entity, suffix = field.split("_landcover_", 1)
        cover = (suffix[:-3] if suffix.endswith("_m2") else suffix).replace("_", " ")
        scope = "residential-unit polygon" if entity == "unit" else "park polygon"
        return f"{cover.title()} land-cover area within the {scope}."
    if field.startswith("unit_population_age_"):
        return "Age-stratified population count aggregated to the residential-unit polygon."
    if field == "unit_population":
        return "Sum of the four released age-group population counts."
    if field.endswith("_poi_count") or "_poi_count_" in field:
        return "Count produced by the documented POI tag and spatial-scope rule."
    return DEFINITIONS.get(field, LABELS.get(field, field))


def allowed_values(field: str) -> str:
    if field == "calendar_day_type":
        return "regular_workday|adjusted_workday|rest_day|public_holiday|spring_festival"
    if field == "osm_routing_network":
        return "walk|drive"
    if field == "unit_housing_price_source":
        return "anjuke_2025_and_lianjia_2019|anjuke_2025_only|lianjia_2019_scaled_only|null"
    if field == "iso_weekday":
        return "1-7"
    return "documented range or source categories"


def null_semantics(field: str) -> str:
    if field in {"unit_housing_price_anjuke2025_scale_yuan_m2", "unit_housing_price_rank", "unit_housing_price_source"}:
        return "No matched 2025 Anjuke or 2019 Lianjia support; 5,317 residential units."
    if field == "holiday_name":
        return "No named holiday for this date."
    if field.startswith("park_housing_"):
        return "No supporting 2025 Anjuke point in the 1,250-m park scope."
    if field in {"park_level", "park_address"}:
        return "Not supplied in the park attribute source."
    return "Null not expected in the core key/measurement domain; see release QC."


def zero_semantics(field: str) -> str:
    if field == "daily_visit_flow":
        return "Zero-flow rows are not stored."
    if field == "origin_centroid_to_park_polygon_distance_km":
        return "Origin centroid lies within the park polygon."
    if "_count" in field:
        return "No matching object in the stated spatial and classification scope."
    if "_landcover_" in field:
        return "No raster area assigned to this class in the polygon."
    if field.startswith("precipitation") or field.startswith("snowfall"):
        return "No daily precipitation or snowfall reported."
    return "Valid numeric zero where physically meaningful; otherwise not expected."


def source_generation(file_name: str, field: str) -> str:
    if file_name == "daily_unit_park_visits.parquet":
        return "Two-stage grid-to-park and grid-to-residential-unit spatial allocation."
    if file_name == "unit_park_distances.parquet":
        return "WGS84/UTM geometry and OSMnx shortest-path processing."
    if file_name == "calendar.csv":
        return "Mutually exclusive transformation of date_features.csv plus ISO weekday from date."
    if file_name == "park_daily_weather.parquet":
        return "Selected and renamed Open-Meteo park-day fields."
    if file_name == "official_visitation_validation.csv":
        return "Selected official-validation audit record or normalized comparison field."
    return "Selected or renamed from the documented residential-unit or park feature table."


def primary_role(file_name: str, field: str) -> str:
    keys = {
        "daily_unit_park_visits.parquet": {"date", "unit_id", "park_id"},
        "residential_units.csv": {"unit_id"},
        "parks.csv": {"park_id"},
        "unit_park_distances.parquet": {"unit_id", "park_id"},
        "calendar.csv": {"date"},
        "park_daily_weather.parquet": {"park_id", "date"},
        "official_visitation_validation.csv": {"selected_validation_group", "对象/公园", "start_date", "end_date"},
    }
    return "primary-key component" if field in keys[file_name] else "attribute"


def build_dictionary(base_dir: Path) -> pd.DataFrame:
    official_path = (
        base_dir
        / "analysis"
        / "outputs"
        / "final_paper"
        / "tables"
        / "final_fig05_official_validation_selected_records.csv"
    )
    official_fields = list(pd.read_csv(official_path, nrows=0, encoding="utf-8-sig").columns)
    files = {
        "daily_unit_park_visits.parquet": (list(FACT_FIELDS.values()), "date x residential unit x park"),
        "residential_units.csv": (list(UNIT_FIELDS.values()), "residential unit"),
        "parks.csv": (list(PARK_FIELDS.values()), "park"),
        "unit_park_distances.parquet": (list(DISTANCE_FIELDS.values()), "residential unit x park"),
        "calendar.csv": (["date", "iso_weekday", "calendar_day_type", "holiday_name"], "date"),
        "park_daily_weather.parquet": (list(WEATHER_FIELDS.values()), "park x date"),
        "official_visitation_validation.csv": (official_fields, "object x event window"),
    }
    expected = {
        "daily_unit_park_visits.parquet": 4,
        "residential_units.csv": 26,
        "parks.csv": 24,
        "unit_park_distances.parquet": 6,
        "calendar.csv": 4,
        "park_daily_weather.parquet": 11,
        "official_visitation_validation.csv": 30,
    }
    rows = []
    for file_name, (fields, grain) in files.items():
        if len(fields) != expected[file_name] or len(fields) != len(set(fields)):
            raise ValueError(f"Unexpected or duplicate fields for {file_name}: {len(fields)}")
        for field in fields:
            if file_name == "official_visitation_validation.csv":
                data_type, unit = official_field_type_unit(field)
                definition = OFFICIAL_DEFINITIONS[field]
                label = field
                nulls = "Null not present in the released 20-record audit table."
                zeros = "Valid only where permitted by the field definition; no released audit value is zero."
            else:
                data_type, unit = field_type_unit(field)
                definition = default_definition(field)
                label = LABELS.get(field, field.replace("_", " ").title())
                nulls = null_semantics(field)
                zeros = zero_semantics(field)
            rows.append(
                {
                    "file": file_name,
                    "field": field,
                    "reader_facing_label": label,
                    "definition": definition,
                    "data_type": data_type,
                    "unit": unit,
                    "record_grain": grain,
                    "field_role": primary_role(file_name, field),
                    "allowed_values": allowed_values(field),
                    "null_semantics": nulls,
                    "zero_semantics": zeros,
                    "source_or_generation": source_generation(file_name, field),
                }
            )

    return pd.DataFrame(rows)


def write_data_dictionary(argv=None) -> None:
    args = _parse_write_data_dictionary_args(argv)
    output = (args.output or args.base_dir / "outputs" / "release_data_dictionary.csv").resolve()
    dictionary = build_dictionary(args.base_dir.resolve())
    output.parent.mkdir(parents=True, exist_ok=True)
    dictionary.to_csv(output, index=False, encoding="utf-8")
    print(f"Wrote {len(dictionary):,} field definitions to {output}")
