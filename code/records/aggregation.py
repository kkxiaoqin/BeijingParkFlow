"""Aggregate raw OD flows, build daily facts and join their analysis attributes."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import duckdb
import pandas as pd

from _common import BASE_DIR, weighted_average_sql


# Chunked destination allocation

def _parse_write_grid_flow_parts_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Allocate daily OD flows to parks and write chunk files.")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--od-file", type=Path, default=None)
    parser.add_argument("--mapping-file", type=Path, default=None)
    parser.add_argument("--parts-dir", type=Path, default=None)
    parser.add_argument("--chunksize", type=int, default=5_000_000)
    parser.add_argument("--overwrite-parts", action="store_true")
    return parser.parse_args(argv)


def _resolve_write_grid_flow_parts_paths(args: argparse.Namespace) -> argparse.Namespace:
    args.od_file = args.od_file or args.base_dir / "grid_park_od_d_daily.csv"
    args.mapping_file = args.mapping_file or args.base_dir / "outputs" / "grid_park_mapping_100m.csv"
    args.parts_dir = args.parts_dir or args.base_dir / "outputs" / "land_to_park_daily_parts"
    return args


def load_mapping(path: Path) -> pd.DataFrame:
    mapping = pd.read_csv(path, dtype={"d_geoid_100": "string"})
    required = {"d_geoid_100", "park_seq", "park_id_100m", "park_name", "district", "weight"}
    missing = required - set(mapping.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    return mapping[
        ["d_geoid_100", "park_seq", "park_id_100m", "park_name", "district", "match_type", "weight"]
    ].copy()


def aggregate_chunk(
    chunk: pd.DataFrame,
    mapping: pd.DataFrame,
) -> pd.DataFrame:
    chunk["o_geoid_100"] = chunk["o_geoid_100"].astype("string")
    chunk["d_geoid_100"] = chunk["d_geoid_100"].astype("string")
    chunk["ds"] = chunk["ds"].astype("string")
    chunk["trip_cnt"] = pd.to_numeric(chunk["trip_cnt"], errors="coerce")
    if chunk["trip_cnt"].isna().any():
        raise ValueError(f"trip_cnt contains {int(chunk['trip_cnt'].isna().sum()):,} missing/non-numeric rows.")
    chunk["avg_duration"] = pd.to_numeric(chunk["avg_duration"], errors="coerce")
    chunk["avg_distance"] = pd.to_numeric(chunk["avg_distance"], errors="coerce")

    merged = chunk.merge(mapping, on="d_geoid_100", how="inner", copy=False)
    if merged.empty:
        return merged

    merged["weighted_trip_cnt"] = merged["trip_cnt"] * merged["weight"]

    duration_valid = merged["avg_duration"].notna() & (merged["avg_duration"] >= 0)
    distance_valid = merged["avg_distance"].notna() & (merged["avg_distance"] >= 0)
    merged["duration_num"] = merged["weighted_trip_cnt"].where(duration_valid, 0.0) * merged["avg_duration"].where(
        duration_valid, 0.0
    )
    merged["duration_den"] = merged["weighted_trip_cnt"].where(duration_valid, 0.0)
    merged["distance_num"] = merged["weighted_trip_cnt"].where(distance_valid, 0.0) * merged["avg_distance"].where(
        distance_valid, 0.0
    )
    merged["distance_den"] = merged["weighted_trip_cnt"].where(distance_valid, 0.0)

    keys = [
        "ds",
        "o_geoid_100",
        "park_seq",
        "park_id_100m",
        "park_name",
        "district",
        "match_type",
    ]
    grouped = (
        merged.groupby(keys, dropna=False, observed=True)[
            ["weighted_trip_cnt", "duration_num", "duration_den", "distance_num", "distance_den"]
        ]
        .sum()
        .reset_index()
    )
    return grouped


def write_parts(args: argparse.Namespace, mapping: pd.DataFrame) -> list[Path]:
    if args.parts_dir.exists() and args.overwrite_parts:
        shutil.rmtree(args.parts_dir)
    args.parts_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(args.parts_dir.glob("part_*.csv"))
    if existing and not args.overwrite_parts:
        print(f"Using existing parts in {args.parts_dir}. Pass --overwrite-parts to rebuild.")
        return existing

    usecols = ["o_geoid_100", "d_geoid_100", "ds", "trip_cnt", "avg_duration", "avg_distance"]
    reader = pd.read_csv(args.od_file, usecols=usecols, chunksize=args.chunksize)
    part_paths: list[Path] = []
    total_rows = 0
    matched_groups = 0

    for idx, chunk in enumerate(reader, start=1):
        total_rows += len(chunk)
        grouped = aggregate_chunk(chunk, mapping)
        if grouped.empty:
            print(f"chunk {idx}: input={len(chunk):,}, matched_groups=0")
            continue
        part_path = args.parts_dir / f"part_{idx:05d}.csv"
        grouped.to_csv(part_path, index=False, encoding="utf-8")
        part_paths.append(part_path)
        matched_groups += len(grouped)
        print(f"chunk {idx}: input={len(chunk):,}, matched_groups={len(grouped):,}, part={part_path.name}")

    print(f"Finished chunks. input_rows={total_rows:,}, part_groups={matched_groups:,}, parts={len(part_paths):,}")
    return part_paths


def write_grid_flow_parts(argv=None) -> None:
    args = _resolve_write_grid_flow_parts_paths(_parse_write_grid_flow_parts_args(argv))
    mapping = load_mapping(args.mapping_file)
    part_paths = write_parts(args, mapping)
    if not part_paths:
        raise RuntimeError("No part files were written; check mapping coverage and input OD file.")


# Global reduction of destination-allocated flows

def _parse_reduce_grid_flow_parts_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Final global aggregation for land-to-park daily part files.")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--parts-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--database", type=Path, default=None)
    parser.add_argument("--temp-dir", type=Path, default=None)
    parser.add_argument("--memory-limit", default="180GB")
    parser.add_argument("--threads", type=int, default=16)
    return parser.parse_args(argv)


def _resolve_reduce_grid_flow_parts_paths(args: argparse.Namespace) -> argparse.Namespace:
    outputs = args.base_dir / "outputs"
    args.parts_dir = args.parts_dir or outputs / "land_to_park_daily_parts"
    args.output = args.output or outputs / "land_to_park_daily.csv"
    args.database = args.database or outputs / "land_to_park_reduce.duckdb"
    args.temp_dir = args.temp_dir or outputs / "duckdb_tmp"
    return args


def reduce_grid_flow_parts(argv=None) -> None:
    args = _resolve_reduce_grid_flow_parts_paths(_parse_reduce_grid_flow_parts_args(argv))
    args.temp_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    part_files = sorted(args.parts_dir.glob("part_*.csv"))
    if not part_files:
        raise FileNotFoundError(f"No part files found under {args.parts_dir}")

    output_tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    if output_tmp.exists():
        output_tmp.unlink()
    if args.output.exists() and args.output.stat().st_size == 0:
        args.output.unlink()

    files_sql = "[" + ", ".join("'" + p.as_posix().replace("'", "''") + "'" for p in part_files) + "]"
    con = duckdb.connect(str(args.database))
    con.execute(f"SET temp_directory='{args.temp_dir.as_posix()}'")
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET threads={args.threads}")
    con.execute("SET preserve_insertion_order=false")

    columns = """
      columns={
        'ds':'VARCHAR',
        'o_geoid_100':'VARCHAR',
        'park_seq':'DOUBLE',
        'park_id_100m':'BIGINT',
        'park_name':'VARCHAR',
        'district':'VARCHAR',
        'match_type':'VARCHAR',
        'weighted_trip_cnt':'DOUBLE',
        'duration_num':'DOUBLE',
        'duration_den':'DOUBLE',
        'distance_num':'DOUBLE',
        'distance_den':'DOUBLE'
      }
    """
    query = f"""
    COPY (
      SELECT
        ds,
        o_geoid_100,
        park_seq,
        park_id_100m,
        park_name,
        district,
        match_type,
        SUM(weighted_trip_cnt) AS trip_cnt,
        CASE
          WHEN SUM(duration_den) > 0 THEN SUM(duration_num) / SUM(duration_den)
          ELSE NULL
        END AS avg_duration,
        CASE
          WHEN SUM(distance_den) > 0 THEN SUM(distance_num) / SUM(distance_den)
          ELSE NULL
        END AS avg_distance
      FROM read_csv({files_sql}, header=true, {columns})
      GROUP BY
        ds,
        o_geoid_100,
        park_seq,
        park_id_100m,
        park_name,
        district,
        match_type
    )
    TO '{output_tmp.as_posix()}'
    WITH (HEADER, DELIMITER ',')
    """
    print(f"Reading parts: {args.parts_dir} ({len(part_files):,} files)", flush=True)
    print(f"Writing temp output: {output_tmp}", flush=True)
    print(f"DuckDB database: {args.database}", flush=True)
    print(f"DuckDB temp dir: {args.temp_dir}", flush=True)
    con.execute(query)
    con.close()

    output_tmp.replace(args.output)
    print(f"Final output: {args.output}", flush=True)
    print(f"Final size bytes: {args.output.stat().st_size:,}", flush=True)


# Origin-weighted daily facts and rollups

LAND_COLUMNS = """
  columns={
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
  }
"""

MAP_COLUMNS = """
  columns={
    'o_geoid_100':'VARCHAR',
    'o_lon':'DOUBLE',
    'o_lat':'DOUBLE',
    'o_wgs84_lon':'DOUBLE',
    'o_wgs84_lat':'DOUBLE',
    'unit_id':'VARCHAR',
    'unit_name':'VARCHAR',
    'district_code':'VARCHAR',
    'intersection_area_m2':'DOUBLE',
    'grid_area_m2':'DOUBLE',
    'intersection_area_ratio':'DOUBLE',
    'matched_area_ratio_sum':'DOUBLE',
    'unit_weight':'DOUBLE',
    'unit_weight_sum':'DOUBLE',
    'match_count':'BIGINT',
    'mapping_method':'VARCHAR'
  }
"""


def _parse_build_daily_facts_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build grid and unit model fact parquet tables.")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--land-to-park", type=Path, default=None)
    parser.add_argument("--grid-to-unit", type=Path, default=None)
    parser.add_argument("--grid-fact-output", type=Path, default=None)
    parser.add_argument("--unit-fact-output", type=Path, default=None)
    parser.add_argument("--qc-output", type=Path, default=None)
    parser.add_argument("--database", type=Path, default=None)
    parser.add_argument("--temp-dir", type=Path, default=None)
    parser.add_argument("--memory-limit", default="120GB")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--skip-grid-fact", action="store_true")
    parser.add_argument("--skip-unit-fact", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _resolve_build_daily_facts_paths(args: argparse.Namespace) -> argparse.Namespace:
    outputs = args.base_dir / "outputs"
    qc = args.base_dir / "qc"
    args.land_to_park = args.land_to_park or outputs / "land_to_park_daily.csv"
    args.grid_to_unit = args.grid_to_unit or outputs / "grid_to_unit_100m.csv"
    args.grid_fact_output = args.grid_fact_output or outputs / "model_fact_grid_to_park_daily.parquet"
    args.unit_fact_output = args.unit_fact_output or outputs / "model_fact_unit_to_park_daily.parquet"
    args.qc_output = args.qc_output or qc / "model_fact_flow_conservation.csv"
    args.database = args.database or outputs / "model_fact_build.duckdb"
    args.temp_dir = args.temp_dir or outputs / "duckdb_model_fact_tmp"
    return args


def check_output(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists. Pass --overwrite to replace it.")
    if path.exists():
        path.unlink()


def build_daily_facts(argv=None) -> None:
    args = _resolve_build_daily_facts_paths(_parse_build_daily_facts_args(argv))
    args.temp_dir.mkdir(parents=True, exist_ok=True)
    args.grid_fact_output.parent.mkdir(parents=True, exist_ok=True)
    args.unit_fact_output.parent.mkdir(parents=True, exist_ok=True)
    args.qc_output.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(args.database))
    con.execute(f"SET temp_directory='{args.temp_dir.as_posix()}'")
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET threads={args.threads}")
    con.execute("SET preserve_insertion_order=false")

    land_sql = f"read_csv('{args.land_to_park.as_posix()}', header=true, {LAND_COLUMNS})"
    map_sql = f"read_csv('{args.grid_to_unit.as_posix()}', header=true, {MAP_COLUMNS})"

    if not args.skip_grid_fact:
        check_output(args.grid_fact_output, args.overwrite)
        print(f"Writing grid fact: {args.grid_fact_output}", flush=True)
        con.execute(
            f"""
            COPY (
              SELECT
                strptime(ds, '%Y%m%d')::DATE AS date,
                ds,
                o_geoid_100,
                CAST(park_seq AS BIGINT) AS park_seq,
                trip_cnt AS daily_flow_count,
                CASE WHEN avg_duration >= 0 THEN avg_duration ELSE NULL END AS avg_duration,
                CASE WHEN avg_distance >= 0 THEN avg_distance ELSE NULL END AS avg_distance
              FROM {land_sql}
            )
            TO '{args.grid_fact_output.as_posix()}'
            WITH (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

    if not args.skip_unit_fact:
        check_output(args.unit_fact_output, args.overwrite)
        avg_duration = weighted_average_sql("avg_duration", "trip_cnt * unit_weight", "avg_duration IS NOT NULL AND avg_duration >= 0")
        avg_distance = weighted_average_sql("avg_distance", "trip_cnt * unit_weight", "avg_distance IS NOT NULL AND avg_distance >= 0")
        print(f"Writing unit fact: {args.unit_fact_output}", flush=True)
        con.execute(
            f"""
            COPY (
              SELECT
                strptime(l.ds, '%Y%m%d')::DATE AS date,
                l.ds,
                m.unit_id,
                CAST(l.park_seq AS BIGINT) AS park_seq,
                SUM(l.trip_cnt * m.unit_weight) AS daily_flow_count,
                {avg_duration} AS avg_duration,
                {avg_distance} AS avg_distance
              FROM {land_sql} AS l
              INNER JOIN {map_sql} AS m
                ON l.o_geoid_100 = m.o_geoid_100
              GROUP BY
                strptime(l.ds, '%Y%m%d')::DATE,
                l.ds,
                m.unit_id,
                CAST(l.park_seq AS BIGINT)
            )
            TO '{args.unit_fact_output.as_posix()}'
            WITH (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

    print(f"Writing flow conservation QC: {args.qc_output}", flush=True)
    con.execute(
        f"""
        COPY (
          WITH source AS (
            SELECT ds, SUM(trip_cnt) AS source_trip_cnt
            FROM {land_sql}
            GROUP BY ds
          ),
          mapped AS (
            SELECT l.ds, SUM(l.trip_cnt * m.unit_weight) AS unit_trip_cnt
            FROM {land_sql} AS l
            INNER JOIN {map_sql} AS m
              ON l.o_geoid_100 = m.o_geoid_100
            GROUP BY l.ds
          )
          SELECT
            s.ds,
            strptime(s.ds, '%Y%m%d')::DATE AS date,
            s.source_trip_cnt,
            m.unit_trip_cnt,
            s.source_trip_cnt - m.unit_trip_cnt AS trip_cnt_diff,
            CASE WHEN s.source_trip_cnt != 0
              THEN (s.source_trip_cnt - m.unit_trip_cnt) / s.source_trip_cnt
              ELSE NULL
            END AS trip_cnt_diff_ratio
          FROM source s
          LEFT JOIN mapped m USING (ds)
          ORDER BY s.ds
        )
        TO '{args.qc_output.as_posix()}'
        WITH (HEADER, DELIMITER ',')
        """
    )
    con.close()
    print("Done.", flush=True)


# Wide analysis table with dimensions attached

def _parse_join_analysis_attributes_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build model_unit_to_park_daily_features.parquet.")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--fact", type=Path, default=None)
    parser.add_argument("--park-features", type=Path, default=None)
    parser.add_argument("--unit-features", type=Path, default=None)
    parser.add_argument("--date-features", type=Path, default=None)
    parser.add_argument("--distance", type=Path, default=None)
    parser.add_argument("--weather", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--database", type=Path, default=None)
    parser.add_argument("--temp-dir", type=Path, default=None)
    parser.add_argument("--memory-limit", default="120GB")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _resolve_join_analysis_attributes_paths(args: argparse.Namespace) -> argparse.Namespace:
    outputs = args.base_dir / "outputs"
    args.fact = args.fact or outputs / "model_fact_unit_to_park_daily.parquet"
    args.park_features = args.park_features or outputs / "park_model_features.csv"
    args.unit_features = args.unit_features or outputs / "unit_model_features.csv"
    args.date_features = args.date_features or outputs / "date_features.csv"
    if args.distance is None:
        od_distance = outputs / "unit_park_od_distance.parquet"
        args.distance = od_distance if od_distance.exists() else outputs / "unit_park_distance.parquet"
    args.weather = args.weather or outputs / "weather" / "park_weather_daily.csv"
    args.output = args.output or outputs / "model_unit_to_park_daily_features.parquet"
    args.database = args.database or outputs / "model_unit_wide.duckdb"
    args.temp_dir = args.temp_dir or outputs / "duckdb_model_wide_tmp"
    return args


def csv_table(path: Path, alias: str) -> str:
    return f"read_csv_auto('{path.as_posix()}', header=true, ignore_errors=true) AS {alias}"


def join_analysis_attributes(argv=None) -> None:
    args = _resolve_join_analysis_attributes_paths(_parse_join_analysis_attributes_args(argv))
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} exists. Pass --overwrite to replace it.")
    if args.output.exists():
        args.output.unlink()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.temp_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(args.database))
    con.execute(f"SET temp_directory='{args.temp_dir.as_posix()}'")
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET threads={args.threads}")
    con.execute("SET preserve_insertion_order=false")

    joins = []
    selects = ["f.*"]
    if args.park_features.exists():
        joins.append(f"LEFT JOIN {csv_table(args.park_features, 'p')} ON CAST(f.park_seq AS BIGINT)=CAST(p.park_seq AS BIGINT)")
        selects.append("p.* EXCLUDE (park_seq)")
    else:
        print(f"Skip missing park features: {args.park_features}", flush=True)
    if args.unit_features.exists():
        joins.append(f"LEFT JOIN {csv_table(args.unit_features, 'u')} ON f.unit_id=u.unit_id")
        selects.append("u.* EXCLUDE (unit_id)")
    else:
        print(f"Skip missing unit features: {args.unit_features}", flush=True)
    if args.date_features.exists():
        joins.append(f"LEFT JOIN {csv_table(args.date_features, 'd')} ON CAST(f.date AS DATE)=CAST(d.date AS DATE)")
        selects.append("d.* EXCLUDE (date)")
    else:
        print(f"Skip missing date features: {args.date_features}", flush=True)
    if args.distance.exists():
        joins.append(
            f"LEFT JOIN parquet_scan('{args.distance.as_posix()}') AS dist "
            "ON f.unit_id=dist.unit_id AND CAST(f.park_seq AS BIGINT)=CAST(dist.park_seq AS BIGINT)"
        )
        selects.append("dist.* EXCLUDE (unit_id, park_seq)")
    else:
        print(f"Skip missing distance: {args.distance}", flush=True)
    if args.weather.exists():
        joins.append(f"LEFT JOIN {csv_table(args.weather, 'w')} ON CAST(f.date AS DATE)=CAST(w.date AS DATE) AND CAST(f.park_seq AS BIGINT)=CAST(w.park_seq AS BIGINT)")
        selects.append("w.* EXCLUDE (date, park_seq)")
    else:
        print(f"Skip missing weather: {args.weather}", flush=True)

    query = f"""
    COPY (
      SELECT {', '.join(selects)}
      FROM parquet_scan('{args.fact.as_posix()}') AS f
      {' '.join(joins)}
    )
    TO '{args.output.as_posix()}'
    WITH (FORMAT PARQUET, COMPRESSION ZSTD)
    """
    print(f"Writing final wide table: {args.output}", flush=True)
    con.execute(query)
    con.close()
    print("Done.", flush=True)
