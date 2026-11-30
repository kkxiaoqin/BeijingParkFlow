"""Build common analysis tables from normalized records or authorized processing outputs."""

from __future__ import annotations

import csv
from pathlib import Path

import duckdb
import pandas as pd
import polars as pl

from .paths import (
    DISTANCE_PARQUET,
    FACT_PARQUET,
    MIN_PARK_EQUIVALENT_RADIUS_M,
    PARK_FEATURES_CSV,
    SCHEMA,
    TABLES,
    UNIT_FEATURES_CSV,
    WIDE_PARQUET,
)


# Rebuild from the normalized records

FILES = {
    "f": "daily_unit_park_visits.parquet",
    "u": "residential_units.csv",
    "p": "parks.csv",
    "distance": "unit_park_distances.parquet",
    "calendar": "calendar.csv",
    "w": "park_daily_weather.parquet",
    "official": "official_visitation_validation.csv",
}


KEYS = {
    "f": "date, unit_id, park_id", "u": "unit_id", "p": "park_id",
    "distance": "unit_id, park_id", "calendar": "date", "w": "park_id, date",
    "official": 'selected_validation_group, "对象/公园", start_date, end_date',
}


def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"


def write_query(con, query, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    options = "FORMAT PARQUET, COMPRESSION ZSTD" if path.suffix == ".parquet" else "FORMAT CSV, HEADER"
    con.execute(f"COPY ({query}) TO {sql_string(path)} ({options})")


def register(con, records):
    dictionary = pd.read_csv(SCHEMA / "data_dictionary.csv", keep_default_na=False)
    for alias, filename in FILES.items():
        path = records / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        param = sql_string(path)
        if path.suffix == ".parquet":
            reader = f"read_parquet({param})"
        else:
            string_columns = {"u": "{'unit_id':'VARCHAR','unit_district_code':'VARCHAR'}"}.get(alias)
            options = f", types={string_columns}" if string_columns else ""
            reader = f"read_csv_auto({param}, sample_size=-1{options})"
        con.execute(f"CREATE TEMP VIEW {alias} AS SELECT * FROM {reader}")
        available = {row[0] for row in con.execute(f"DESCRIBE {alias}").fetchall()}
        expected = set(dictionary.loc[dictionary["file"].eq(filename), "field"])
        if missing := expected - available:
            raise ValueError(f"{filename}: missing fields {sorted(missing)}")


def validate(con, qc_directory):
    rows = []
    for name, key in KEYS.items():
        columns = key.split(", ")
        null_condition = " OR ".join(f"{col} IS NULL" for col in columns)
        n, duplicates, nulls = con.execute(
            f"SELECT count(*), count(*) - count(DISTINCT ({key})), count(*) FILTER (WHERE {null_condition}) FROM {name}"
        ).fetchone()
        rows += [(FILES[name], "rows", n), (FILES[name], "duplicate_keys", duplicates), (FILES[name], "null_keys", nulls)]
    checks = {
        "nonpositive_or_invalid_flow": "SELECT count(*) FROM f WHERE daily_visit_flow IS NULL OR NOT isfinite(daily_visit_flow) OR daily_visit_flow<=0",
        "invalid_routed_distance": "SELECT count(*) FROM distance WHERE osm_route_distance_km IS NULL OR NOT isfinite(osm_route_distance_km) OR osm_route_distance_km<0",
        "invalid_straight_line_distance": "SELECT count(*) FROM distance WHERE centroid_to_centroid_distance_km IS NULL OR NOT isfinite(centroid_to_centroid_distance_km) OR centroid_to_centroid_distance_km<0",
        "unmatched_facts": """SELECT count(*) FROM f
            LEFT JOIN u USING (unit_id) LEFT JOIN p USING (park_id)
            LEFT JOIN calendar USING (date) LEFT JOIN w USING (park_id,date)
            LEFT JOIN distance USING (unit_id,park_id)
            WHERE u.unit_id IS NULL OR p.park_id IS NULL OR calendar.date IS NULL
               OR w.park_id IS NULL OR distance.unit_id IS NULL""",
        "calendar_gaps": "SELECT coalesce(date_diff('day', min(date), max(date))+1-count(*),1) FROM calendar",
        "invalid_calendar_fields": """SELECT count(*) FROM calendar WHERE iso_weekday IS DISTINCT FROM isodow(date)
           OR calendar_day_type IS NULL OR calendar_day_type NOT IN
           ('regular_workday','adjusted_workday','rest_day','public_holiday','spring_festival')""",
        "missing_weather_keys": "SELECT (SELECT count(*) FROM p)*(SELECT count(*) FROM calendar)-count(*) FROM w",
        "weather_orphan_keys": "SELECT count(*) FROM w LEFT JOIN p USING (park_id) LEFT JOIN calendar USING (date) WHERE p.park_id IS NULL OR calendar.date IS NULL",
    }
    rows.extend(("release", label, con.execute(sql).fetchone()[0]) for label, sql in checks.items())
    qc_directory.mkdir(parents=True, exist_ok=True)
    with (qc_directory / "normalized_record_checks.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["record", "check", "value"])
        writer.writerows(rows)
    failed = [(file, name, n) for file, name, n in rows if (name != "rows" and n != 0) or (name == "rows" and n == 0)]
    if failed:
        raise ValueError(f"Normalized record checks failed: {failed}; see normalized_record_checks.csv")


def density_values(inputs):
    """Use the recorded ASPECT zonal mean, never population divided by area."""
    if path := inputs.get("unit_density_csv"):
        frame = pd.read_csv(path, dtype={"unit_id": "string"})
        return frame[["unit_id", "unit_pop_density_persons_per_ha_mean"]]
    if inputs.get("population_density_raster") and inputs.get("unit_geometry"):
        import geopandas as gpd
        from rasterstats import zonal_stats

        units = gpd.read_file(inputs["unit_geometry"]).to_crs(4326)
        stats = zonal_stats(
            units.geometry, str(inputs["population_density_raster"]),
            stats=["mean"], nodata=None, all_touched=True,
        )
        return pd.DataFrame({
            "unit_id": units["unit_id"].astype(str),
            "unit_pop_density_persons_per_ha_mean": [r.get("mean") for r in stats],
        })
    return None


def build_from_normalized_records(records, work, inputs, settings):
    """Return whether the historical density feature is available."""
    tables = work / "analysis" / "outputs" / "tables"
    outputs = work / "outputs"
    work.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as con:
        con.execute(f"SET memory_limit = {sql_string(settings['memory_limit'])}")
        con.execute(f"SET threads = {int(settings['threads'])}")
        con.execute(f"SET temp_directory = {sql_string(work / 'duckdb_tmp')}")
        con.execute("SET preserve_insertion_order=false")
        register(con, records)
        validate(con, work / "qc")
        density = density_values(inputs)
        if density is not None:
            density = density.copy()
            density["unit_id"] = density["unit_id"].astype("string")
            if density["unit_id"].isna().any() or not density["unit_id"].is_unique:
                raise ValueError("Unit density sidecar must have one row per non-null unit_id")
            con.register("density_input", density)
        else:
            con.execute("CREATE TEMP VIEW density_input AS SELECT NULL::VARCHAR AS unit_id, NULL::DOUBLE AS unit_pop_density_persons_per_ha_mean WHERE false")
        con.execute("""CREATE TEMP VIEW units AS SELECT
              u.unit_id, u.unit_name, u.unit_district_code AS district_code,
              u.unit_area_m2, u.unit_centroid_lon, u.unit_centroid_lat, u.unit_population AS unit_pop_total,
              d.unit_pop_density_persons_per_ha_mean::DOUBLE AS unit_pop_density_persons_per_ha_mean,
              u.unit_population_age_0_14 / nullif(u.unit_population,0) AS unit_age0_14_ratio,
              u.unit_population_age_65_plus / nullif(u.unit_population,0) AS unit_age65above_ratio,
              u.unit_poi_count AS unit_total_poi_count,
              1000000*u.unit_poi_count / nullif(u.unit_area_m2,0) AS unit_poi_density_per_km2,
              u.unit_bus_related_poi_count AS unit_bus_stations_count,
              u.unit_metro_rail_related_poi_count AS unit_metro_stations_count,
              u.unit_housing_price_anjuke2025_scale_yuan_m2 AS house_price_2025_equivalent,
              u.unit_housing_price_rank AS house_price_spatial_rank_fused
              FROM u LEFT JOIN density_input d USING (unit_id)""")
        con.execute(f"""CREATE TEMP VIEW parks AS SELECT
              p.park_id AS park_seq, p.park_name, p.park_jurisdiction AS district, p.park_type, p.park_level,
              p.park_area_m2/1000000.0 AS park_area_km2_calc,
              sqrt(p.park_area_m2/pi()) AS park_equivalent_radius_m,
              p.park_centroid_lon AS park_centroid_lon_calc, p.park_centroid_lat AS park_centroid_lat_calc,
              p.park_poi_count_inside AS park_poi_inside_total_count,
              p.park_poi_count_within_500m AS park_poi_500m_total_count,
              p.park_bus_related_poi_count_within_500m AS park_bus_stations_500m,
              p.park_metro_rail_related_poi_count_within_500m AS park_metro_stations_500m,
              p.park_housing_price_mean_within_1250m_yuan_m2 AS park_house_price_mean
              FROM p WHERE sqrt(p.park_area_m2/pi()) >= {float(settings['minimum_park_radius_m'])}""")
        con.execute("""CREATE TEMP VIEW dist AS SELECT unit_id, park_id AS park_seq,
              centroid_to_centroid_distance_km AS euclidean_centroid_distance_km,
              origin_centroid_to_park_polygon_distance_km AS euclidean_boundary_distance_km,
              osm_route_distance_km AS osm_network_distance_km,
              osm_routing_network AS osm_network_type,
              osm_route_distance_km/nullif(centroid_to_centroid_distance_km,0) AS osm_route_to_euclidean_ratio,
              NULL::VARCHAR AS osm_route_fallback
              FROM distance""")
        con.execute("""CREATE TEMP VIEW selected AS SELECT f.date, f.unit_id, f.park_id AS park_seq,
              f.daily_visit_flow AS flow, dist.osm_network_distance_km, dist.euclidean_centroid_distance_km
              FROM f JOIN parks ON f.park_id=parks.park_seq
              JOIN dist ON f.unit_id=dist.unit_id AND f.park_id=dist.park_seq""")
        con.execute("""CREATE TEMP VIEW cal AS SELECT date,
              CASE calendar_day_type WHEN 'regular_workday' THEN 'workday' WHEN 'adjusted_workday' THEN 'workday'
                   WHEN 'public_holiday' THEN 'holiday' ELSE calendar_day_type END AS date_type
              FROM calendar""")
        con.execute("""CREATE TEMP TABLE park_daily AS SELECT date, park_seq,
                  sum(flow) AS park_daily_total_flow, count(*) AS active_edges,
                  count(DISTINCT unit_id) AS source_units,
                  sum(flow*osm_network_distance_km)/sum(flow) AS flow_weighted_osm_distance_km
                  FROM selected GROUP BY date, park_seq""")
        write_query(con, """SELECT d.*, cal.date_type, parks.park_name, parks.district, parks.park_type, parks.park_level,
                w.precipitation_sum_mm AS weather_precipitation_sum, w.temperature_mean_c AS weather_temperature_2m_mean
                FROM park_daily d JOIN parks USING(park_seq) JOIN cal USING(date)
                JOIN w ON w.park_id=d.park_seq AND w.date=d.date ORDER BY d.date, d.park_seq""",
            tables / "park_daily_metrics.parquet")
        write_query(con, """WITH totals AS (
                SELECT date, sum(flow) AS total_flow, count(*) AS active_edges, count(DISTINCT unit_id) AS active_units,
                count(DISTINCT park_seq) AS active_parks,
                sum(flow*osm_network_distance_km)/sum(flow) AS flow_weighted_osm_distance_km,
                sum(flow*euclidean_centroid_distance_km)/sum(flow) AS flow_weighted_euclidean_distance_km
                FROM selected GROUP BY date
              ), wx AS (
                SELECT d.date,
                sum(w.precipitation_sum_mm*d.active_edges)/nullif(sum(d.active_edges) FILTER (WHERE w.precipitation_sum_mm IS NOT NULL),0) AS mean_park_precipitation_sum,
                sum(w.temperature_mean_c*d.active_edges)/nullif(sum(d.active_edges) FILTER (WHERE w.temperature_mean_c IS NOT NULL),0) AS mean_park_temperature_2m_mean
                FROM park_daily d JOIN w ON w.park_id=d.park_seq AND w.date=d.date GROUP BY d.date
              ) SELECT t.*, cal.date_type, wx.mean_park_precipitation_sum, wx.mean_park_temperature_2m_mean
              FROM totals t JOIN cal USING(date) JOIN wx USING(date) ORDER BY date""", tables / "daily_network_metrics.parquet")
        con.execute("""CREATE TEMP TABLE pairs AS SELECT unit_id, park_seq, sum(flow) AS total_flow,
                     count(*) AS active_days FROM selected GROUP BY unit_id, park_seq""")
        write_query(con, """SELECT pairs.*, units.* EXCLUDE(unit_id), parks.* EXCLUDE(park_seq),
                dist.* EXCLUDE(unit_id,park_seq) FROM pairs JOIN units USING(unit_id)
                JOIN parks USING(park_seq) JOIN dist USING(unit_id,park_seq) ORDER BY unit_id, park_seq""",
            tables / "od_pair_aggregate_features.parquet")
        write_query(con, """SELECT t.*, units.* EXCLUDE(unit_id)
                FROM (SELECT unit_id, sum(total_flow) AS unit_total_flow, count(*) AS visited_parks FROM pairs GROUP BY unit_id) t
                JOIN units USING(unit_id) ORDER BY unit_id""", tables / "unit_visit_summary.parquet")
        write_query(con, """SELECT t.*, parks.* EXCLUDE(park_seq)
                FROM (SELECT park_seq, sum(total_flow) AS park_total_flow, count(*) AS source_units FROM pairs GROUP BY park_seq) t
                JOIN parks USING(park_seq) ORDER BY park_total_flow DESC, park_seq""", tables / "park_visit_summary.parquet")
        write_query(con, "SELECT * FROM dist ORDER BY unit_id, park_seq", outputs / "unit_park_od_distance.parquet")
        diagnostics = con.execute("""SELECT count(*), count(DISTINCT unit_id), count(DISTINCT park_seq),
                        sum(total_flow) FROM pairs""").fetchone()
        pd.DataFrame([diagnostics], columns=["observed_pairs", "observed_units", "observed_parks", "total_flow"]).to_csv(
            work / "qc" / "analysis_base.csv", index=False
        )
        density_available = density is not None
        if density_available:
            unmatched = con.execute("""SELECT count(*) FROM (SELECT DISTINCT unit_id FROM pairs) p
                    LEFT JOIN density_input USING(unit_id) WHERE density_input.unit_id IS NULL""").fetchone()[0]
            if unmatched:
                raise ValueError(f"The density input is missing {unmatched} observed unit ID(s); use null for a true NoData value.")
            counts = con.execute("""SELECT count(*) FROM units WHERE unit_id IN (SELECT unit_id FROM pairs)
                        AND unit_pop_density_persons_per_ha_mean IS NOT NULL""").fetchone()[0]
            if not counts:
                raise ValueError("Density sidecar did not match any observed unit with a non-null value")
    return density_available


# Build from authorized processing outputs

def write_lazy(lf: pl.LazyFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        lf.sink_parquet(path)
    except pl.exceptions.InvalidOperationError as exc:
        if "not yet supported in standard engine" not in str(exc):
            raise
        # The locked Polars version cannot sink every aggregation plan.
        # Stream the input and materialize only the aggregated result.
        lf.collect(streaming=True).write_parquet(path)
    print(f"wrote {path}")


def first_cols(columns: list[str]) -> list[pl.Expr]:
    return [pl.col(c).first().alias(c) for c in columns]


def valid_parks() -> pl.LazyFrame:
    return (
        pl.scan_csv(PARK_FEATURES_CSV, infer_schema_length=20000)
        .filter(pl.col("park_equivalent_radius_m") >= MIN_PARK_EQUIVALENT_RADIUS_M)
        .select("park_seq")
        .unique()
    )


def build_daily_metrics(scan: pl.LazyFrame) -> None:
    flow = pl.col("daily_flow_count")
    daily = (
        scan.group_by(
            [
                "date",
                "ds",
                "month",
                "date_type",
                "date_type_cn",
                "is_weekend",
                "is_official_holiday",
                "is_spring_festival",
                "is_adjusted_workday",
                "anomaly_flag",
            ]
        )
        .agg(
            [
                flow.sum().alias("total_flow"),
                pl.len().alias("active_edges"),
                pl.col("unit_id").n_unique().alias("active_units"),
                pl.col("park_seq").n_unique().alias("active_parks"),
                ((flow * pl.col("osm_network_distance_km")).sum() / flow.sum()).alias("flow_weighted_osm_distance_km"),
                ((flow * pl.col("euclidean_centroid_distance_km")).sum() / flow.sum()).alias(
                    "flow_weighted_euclidean_distance_km"
                ),
                ((flow * pl.col("avg_distance")).sum() / flow.sum()).alias("flow_weighted_source_avg_distance"),
                (
                    (flow * pl.col("avg_duration")).sum()
                    / pl.when(pl.col("avg_duration").is_not_null()).then(flow).otherwise(0).sum()
                ).alias("flow_weighted_avg_duration"),
                pl.col("weather_precipitation_sum").mean().alias("mean_park_precipitation_sum"),
                pl.col("weather_temperature_2m_mean").mean().alias("mean_park_temperature_2m_mean"),
            ]
        )
        .sort("date")
    )
    write_lazy(daily, TABLES / "daily_network_metrics.parquet")


def build_park_daily_metrics(scan: pl.LazyFrame) -> None:
    flow = pl.col("daily_flow_count")
    static_cols = [
        "park_name",
        "district",
        "park_type",
        "park_level",
        "park_equivalent_radius_m",
        "park_area_km2_calc",
        "park_centroid_lon_calc",
        "park_centroid_lat_calc",
        "date_type",
        "date_type_cn",
        "is_weekend",
        "is_official_holiday",
        "is_spring_festival",
        "is_adjusted_workday",
        "anomaly_flag",
        "weather_temperature_2m_mean",
        "weather_precipitation_sum",
        "weather_rain_sum",
        "weather_snowfall_sum",
        "weather_wind_speed_10m_max",
        "weather_cloud_cover_mean",
    ]
    park_daily = (
        scan.group_by(["date", "ds", "park_seq"])
        .agg(
            [
                flow.sum().alias("park_daily_total_flow"),
                pl.len().alias("active_edges"),
                pl.col("unit_id").n_unique().alias("source_units"),
                ((flow * pl.col("osm_network_distance_km")).sum() / flow.sum()).alias("flow_weighted_osm_distance_km"),
                *first_cols(static_cols),
            ]
        )
        .with_columns((pl.col("weather_precipitation_sum") > 0).alias("is_rain_day"))
        .sort(["date", "park_seq"])
    )
    write_lazy(park_daily, TABLES / "park_daily_metrics.parquet")


def build_od_pair_aggregate_from_fact(fact: pl.LazyFrame) -> None:
    flow = pl.col("daily_flow_count")
    od_flow = (
        fact.group_by(["unit_id", "park_seq"])
        .agg(
            [
                flow.sum().alias("total_flow"),
                flow.mean().alias("mean_active_day_flow"),
                pl.len().alias("active_days"),
                pl.col("date").min().alias("first_active_date"),
                pl.col("date").max().alias("last_active_date"),
                (
                    (flow * pl.col("avg_duration")).sum()
                    / pl.when(pl.col("avg_duration").is_not_null()).then(flow).otherwise(0).sum()
                ).alias("flow_weighted_avg_duration"),
                ((flow * pl.col("avg_distance")).sum() / flow.sum()).alias("flow_weighted_source_avg_distance"),
            ]
        )
        .with_columns(
            [
                (pl.col("total_flow") / pl.col("active_days")).alias("mean_flow_per_active_day"),
                (pl.col("active_days") / 400.0).alias("active_day_share"),
            ]
        )
    )

    unit_cols = [
        "unit_name",
        "district_code",
        "unit_area_m2",
        "unit_centroid_lon",
        "unit_centroid_lat",
        "unit_pop_total",
        "unit_pop_density_persons_per_ha_mean",
        "unit_age0_14_ratio",
        "unit_age65above_ratio",
        "unit_total_poi_count",
        "unit_poi_density_per_km2",
        "unit_bus_stations_count",
        "unit_metro_stations_count",
        "house_price_2025_equivalent",
        "house_price_spatial_rank_fused",
    ]
    park_cols = [
        "park_name",
        "district",
        "park_type",
        "park_level",
        "park_equivalent_radius_m",
        "park_area_km2_calc",
        "park_centroid_lon_calc",
        "park_centroid_lat_calc",
        "park_poi_inside_total_count",
        "park_poi_500m_total_count",
        "park_bus_stations_500m",
        "park_metro_stations_500m",
        "buffer_total_pop_total",
        "park_house_price_mean",
    ]
    distance_cols = [
        "unit_id",
        "park_seq",
        "euclidean_centroid_distance_km",
        "euclidean_boundary_distance_km",
        "osm_network_distance_km",
        "osm_network_distance_with_snap_km",
        "osm_network_type",
        "osm_route_to_euclidean_ratio",
        "osm_route_fallback",
    ]

    unit_features = (
        pl.scan_csv(UNIT_FEATURES_CSV, infer_schema_length=20000)
        .with_columns(pl.col("unit_id").cast(pl.Utf8))
        .select(["unit_id", *unit_cols])
    )
    park_features = (
        pl.scan_csv(PARK_FEATURES_CSV, infer_schema_length=20000)
        .filter(pl.col("park_equivalent_radius_m") >= MIN_PARK_EQUIVALENT_RADIUS_M)
        .select(["park_seq", *park_cols])
    )
    distance = pl.scan_parquet(DISTANCE_PARQUET).select(distance_cols)

    od_pair = (
        od_flow.join(valid_parks(), on="park_seq", how="inner")
        .join(distance, on=["unit_id", "park_seq"], how="left")
        .join(unit_features, on="unit_id", how="left")
        .join(park_features, on="park_seq", how="left")
        .with_columns(
            [
                pl.when(pl.col("active_days") >= 200)
                .then(pl.lit("stable_200plus_days"))
                .when(pl.col("active_days") >= 40)
                .then(pl.lit("recurrent_40_199_days"))
                .when(pl.col("active_days") >= 8)
                .then(pl.lit("occasional_8_39_days"))
                .otherwise(pl.lit("incidental_1_7_days"))
                .alias("edge_stability_class"),
            ]
        )
    )
    write_lazy(od_pair, TABLES / "od_pair_aggregate_features.parquet")


def build_node_summaries_from_fact(fact: pl.LazyFrame) -> None:
    flow = pl.col("daily_flow_count")
    unit_cols = [
        "unit_name",
        "district_code",
        "unit_area_m2",
        "unit_centroid_lon",
        "unit_centroid_lat",
        "unit_pop_total",
        "unit_pop_density_persons_per_ha_mean",
        "house_price_2025_equivalent",
        "house_price_spatial_rank_fused",
        "unit_total_poi_count",
        "unit_poi_density_per_km2",
    ]
    park_cols = [
        "park_name",
        "district",
        "park_type",
        "park_level",
        "park_equivalent_radius_m",
        "park_area_km2_calc",
        "park_centroid_lon_calc",
        "park_centroid_lat_calc",
        "buffer_total_pop_total",
        "park_house_price_mean",
        "park_poi_500m_total_count",
    ]
    unit_features = (
        pl.scan_csv(UNIT_FEATURES_CSV, infer_schema_length=20000)
        .with_columns(pl.col("unit_id").cast(pl.Utf8))
        .select(["unit_id", *unit_cols])
    )
    park_features = (
        pl.scan_csv(PARK_FEATURES_CSV, infer_schema_length=20000)
        .filter(pl.col("park_equivalent_radius_m") >= MIN_PARK_EQUIVALENT_RADIUS_M)
        .select(["park_seq", *park_cols])
    )
    od_pair = pl.scan_parquet(TABLES / "od_pair_aggregate_features.parquet")

    unit_distance = (
        od_pair.group_by("unit_id")
        .agg(
            [
                ((pl.col("total_flow") * pl.col("osm_network_distance_km")).sum() / pl.col("total_flow").sum()).alias(
                    "flow_weighted_osm_distance_km"
                ),
                ((pl.col("total_flow") * pl.col("euclidean_centroid_distance_km")).sum() / pl.col("total_flow").sum()).alias(
                    "flow_weighted_euclidean_distance_km"
                ),
            ]
        )
    )
    park_distance = (
        od_pair.group_by("park_seq")
        .agg(
            [
                ((pl.col("total_flow") * pl.col("osm_network_distance_km")).sum() / pl.col("total_flow").sum()).alias(
                    "flow_weighted_osm_distance_km"
                ),
                ((pl.col("total_flow") * pl.col("euclidean_centroid_distance_km")).sum() / pl.col("total_flow").sum()).alias(
                    "flow_weighted_euclidean_distance_km"
                ),
            ]
        )
    )

    unit_summary = (
        fact.join(valid_parks(), on="park_seq", how="inner")
        .group_by("unit_id")
        .agg(
            [
                flow.sum().alias("unit_total_flow"),
                pl.len().alias("unit_active_edges_days"),
                pl.col("date").n_unique().alias("active_days"),
                pl.col("park_seq").n_unique().alias("visited_parks"),
                ((flow * pl.col("avg_distance")).sum() / flow.sum()).alias("flow_weighted_source_avg_distance"),
            ]
        )
        .join(unit_distance, on="unit_id", how="left")
        .join(unit_features, on="unit_id", how="left")
        .with_columns((pl.col("unit_total_flow") / pl.col("unit_pop_total")).alias("flow_per_resident"))
    )
    write_lazy(unit_summary, TABLES / "unit_visit_summary.parquet")

    park_summary = (
        fact.join(valid_parks(), on="park_seq", how="inner")
        .group_by("park_seq")
        .agg(
            [
                flow.sum().alias("park_total_flow"),
                pl.len().alias("park_active_edges_days"),
                pl.col("date").n_unique().alias("active_days"),
                pl.col("unit_id").n_unique().alias("source_units"),
                ((flow * pl.col("avg_distance")).sum() / flow.sum()).alias("flow_weighted_source_avg_distance"),
            ]
        )
        .join(park_distance, on="park_seq", how="left")
        .join(park_features, on="park_seq", how="left")
        .sort("park_total_flow", descending=True)
    )
    write_lazy(park_summary, TABLES / "park_visit_summary.parquet")


def build_from_authorized_outputs() -> None:
    cols = [
        "date",
        "ds",
        "month",
        "unit_id",
        "park_seq",
        "daily_flow_count",
        "avg_duration",
        "avg_distance",
        "date_type",
        "date_type_cn",
        "is_weekend",
        "is_official_holiday",
        "is_spring_festival",
        "is_adjusted_workday",
        "anomaly_flag",
        "unit_name",
        "district_code",
        "unit_area_m2",
        "unit_centroid_lon",
        "unit_centroid_lat",
        "unit_pop_total",
        "unit_pop_density_persons_per_ha_mean",
        "unit_age0_14_ratio",
        "unit_age65above_ratio",
        "unit_total_poi_count",
        "unit_poi_density_per_km2",
        "unit_bus_stations_count",
        "unit_metro_stations_count",
        "house_price_2025_equivalent",
        "house_price_spatial_rank_fused",
        "park_name",
        "district",
        "park_type",
        "park_level",
        "park_equivalent_radius_m",
        "park_area_km2_calc",
        "park_centroid_lon_calc",
        "park_centroid_lat_calc",
        "park_poi_inside_total_count",
        "park_poi_500m_total_count",
        "park_bus_stations_500m",
        "park_metro_stations_500m",
        "buffer_total_pop_total",
        "park_house_price_mean",
        "weather_temperature_2m_mean",
        "weather_precipitation_sum",
        "weather_rain_sum",
        "weather_snowfall_sum",
        "weather_wind_speed_10m_max",
        "weather_cloud_cover_mean",
        "euclidean_centroid_distance_km",
        "euclidean_boundary_distance_km",
        "osm_network_distance_km",
        "osm_network_distance_with_snap_km",
        "osm_network_type",
        "osm_route_to_euclidean_ratio",
        "osm_route_fallback",
    ]
    scan = (
        pl.scan_parquet(WIDE_PARQUET)
        .select(cols)
        .filter(pl.col("park_equivalent_radius_m") >= MIN_PARK_EQUIVALENT_RADIUS_M)
    )
    if not (TABLES / "daily_network_metrics.parquet").exists():
        build_daily_metrics(scan)
    else:
        print(f"skip existing {TABLES / 'daily_network_metrics.parquet'}")
    if not (TABLES / "park_daily_metrics.parquet").exists():
        build_park_daily_metrics(scan)
    else:
        print(f"skip existing {TABLES / 'park_daily_metrics.parquet'}")

    fact = pl.scan_parquet(FACT_PARQUET)
    build_od_pair_aggregate_from_fact(fact)
    build_node_summaries_from_fact(fact)


if __name__ == "__main__":
    build_from_authorized_outputs()
