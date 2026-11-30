"""Validate flow allocation, aggregation, model tables, and null and zero semantics."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from _common import BASE_DIR


# Destination mapping and raw-OD sample checks

def _parse_audit_destination_mapping_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write a markdown QC report for park OD outputs.")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--mapping-file", type=Path, default=None)
    parser.add_argument("--od-file", type=Path, default=None)
    parser.add_argument("--output-file", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--od-sample-rows", type=int, default=2_000_000)
    return parser.parse_args(argv)


def _resolve_audit_destination_mapping_paths(args: argparse.Namespace) -> argparse.Namespace:
    args.mapping_file = args.mapping_file or args.base_dir / "outputs" / "grid_park_mapping_100m.csv"
    args.od_file = args.od_file or args.base_dir / "grid_park_od_d_daily.csv"
    args.output_file = args.output_file or args.base_dir / "outputs" / "land_to_park_daily.csv"
    args.report = args.report or args.base_dir / "qc" / "qc_report.md"
    return args


def format_count(value: int | float) -> str:
    if isinstance(value, float):
        return f"{value:,.4f}"
    return f"{value:,}"


def mapping_qc(mapping_file: Path) -> list[str]:
    mapping = pd.read_csv(mapping_file, dtype={"d_geoid_100": "string"})
    weight_sum = mapping.groupby("d_geoid_100")["weight"].sum()
    lines = [
        "## 1. 映射表检查",
        "",
        f"- 文件：`{mapping_file}`",
        f"- 映射行数：{format_count(len(mapping))}",
        f"- 目的地网格数：{format_count(mapping['d_geoid_100'].nunique())}",
        f"- 公园数（按原始序号 park_seq）：{format_count(mapping['park_seq'].nunique())}",
        f"- 单网格最多匹配公园数：{format_count(int(mapping['match_count'].max()))}",
        f"- 权重合计最小值：{weight_sum.min():.6f}",
        f"- 权重合计最大值：{weight_sum.max():.6f}",
        "",
        "匹配类型分布：",
        "",
        "```text",
        mapping["match_type"].value_counts(dropna=False).to_string(),
        "```",
        "",
    ]
    bad_weights = ((weight_sum - 1.0).abs() > 1e-6).sum()
    lines.append(f"- 权重不等于 1 的目的地网格数：{format_count(int(bad_weights))}")
    lines.append("")
    return lines


def od_sample_qc(od_file: Path, mapping_file: Path, sample_rows: int) -> list[str]:
    mapping_ids = set(pd.read_csv(mapping_file, usecols=["d_geoid_100"], dtype={"d_geoid_100": "string"})["d_geoid_100"])
    sample = pd.read_csv(
        od_file,
        usecols=["o_geoid_100", "d_geoid_100", "ds", "trip_cnt", "avg_duration", "avg_distance"],
        nrows=sample_rows,
        dtype={"o_geoid_100": "string", "d_geoid_100": "string", "ds": "string"},
    )
    matched = sample["d_geoid_100"].isin(mapping_ids)
    lines = [
        "## 2. OD 样本检查",
        "",
        f"- 样本行数：{format_count(len(sample))}",
        f"- 样本目的地可映射行数：{format_count(int(matched.sum()))}",
        f"- 样本目的地映射率：{matched.mean() * 100:.2f}%",
        f"- 样本日期范围：{sample['ds'].min()} - {sample['ds'].max()}",
        f"- 样本 trip_cnt 总和：{format_count(float(pd.to_numeric(sample['trip_cnt'], errors='coerce').sum()))}",
        f"- `avg_duration=-1` 行数：{format_count(int((pd.to_numeric(sample['avg_duration'], errors='coerce') < 0).sum()))}",
        "",
    ]
    return lines


def output_qc(output_file: Path) -> list[str]:
    if not output_file.exists():
        return [
            "## 3. 输出表检查",
            "",
            f"- 输出表尚不存在：`{output_file}`",
            "",
        ]
    sample = pd.read_csv(output_file, nrows=2_000_000, dtype={"ds": "string", "o_geoid_100": "string"})
    lines = [
        "## 3. 输出表检查",
        "",
        f"- 文件：`{output_file}`",
        f"- 抽样读取行数：{format_count(len(sample))}",
        f"- 日期范围：{sample['ds'].min()} - {sample['ds'].max()}",
        f"- 来源网格数：{format_count(sample['o_geoid_100'].nunique())}",
        f"- 公园数（按原始序号 park_seq）：{format_count(sample['park_seq'].nunique())}",
        f"- 抽样 trip_cnt 总和：{format_count(float(pd.to_numeric(sample['trip_cnt'], errors='coerce').sum()))}",
        "",
    ]
    return lines


def audit_destination_mapping(argv=None) -> None:
    args = _resolve_audit_destination_mapping_paths(_parse_audit_destination_mapping_args(argv))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 新公园数据处理质检报告",
        "",
        "> 本报告为轻量质检；完整流量守恒需要扫描全量 OD，建议在正式运行后补充。",
        "",
    ]
    lines.extend(mapping_qc(args.mapping_file))
    lines.extend(od_sample_qc(args.od_file, args.mapping_file, args.od_sample_rows))
    lines.extend(output_qc(args.output_file))
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(f"QC report written to {args.report}")


# Reduction and conservation checks

FINAL_COLUMNS = """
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

PART_COLUMNS = """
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


def _parse_audit_grid_flow_reduction_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate final land_to_park_daily.csv.")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--final-file", type=Path, default=None)
    parser.add_argument("--parts-dir", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--database", type=Path, default=None)
    parser.add_argument("--temp-dir", type=Path, default=None)
    parser.add_argument("--memory-limit", default="180GB")
    parser.add_argument("--threads", type=int, default=16)
    return parser.parse_args(argv)


def _resolve_audit_grid_flow_reduction_paths(args: argparse.Namespace) -> argparse.Namespace:
    outputs = args.base_dir / "outputs"
    args.final_file = args.final_file or outputs / "land_to_park_daily.csv"
    args.parts_dir = args.parts_dir or outputs / "land_to_park_daily_parts"
    args.report = args.report or args.base_dir / "qc" / "final_output_validation.md"
    args.database = args.database or outputs / "final_output_validation.duckdb"
    args.temp_dir = args.temp_dir or outputs / "duckdb_validate_tmp"
    return args


def scalar(con: duckdb.DuckDBPyConnection, sql: str):
    return con.execute(sql).fetchone()[0]


def audit_grid_flow_reduction(argv=None) -> None:
    args = _resolve_audit_grid_flow_reduction_paths(_parse_audit_grid_flow_reduction_args(argv))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.temp_dir.mkdir(parents=True, exist_ok=True)

    part_files = sorted(args.parts_dir.glob("part_*.csv"))
    if not args.final_file.exists():
        raise FileNotFoundError(args.final_file)
    if not part_files:
        raise FileNotFoundError(f"No part files found in {args.parts_dir}")

    part_files_sql = "[" + ", ".join("'" + p.as_posix().replace("'", "''") + "'" for p in part_files) + "]"
    final_sql = f"read_csv('{args.final_file.as_posix()}', header=true, {FINAL_COLUMNS})"
    parts_sql = f"read_csv({part_files_sql}, header=true, {PART_COLUMNS})"

    con = duckdb.connect(str(args.database))
    con.execute(f"SET temp_directory='{args.temp_dir.as_posix()}'")
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET threads={args.threads}")
    con.execute("SET preserve_insertion_order=false")

    print("Checking final file core stats...", flush=True)
    final_stats = con.execute(
        f"""
        SELECT
          COUNT(*) AS row_count,
          COUNT(DISTINCT ds) AS date_count,
          MIN(ds) AS min_ds,
          MAX(ds) AS max_ds,
          COUNT(DISTINCT o_geoid_100) AS origin_count,
          COUNT(DISTINCT park_seq) AS park_count,
          SUM(trip_cnt) AS total_trip_cnt,
          SUM(CASE WHEN trip_cnt < 0 THEN 1 ELSE 0 END) AS negative_trip_rows,
          SUM(CASE WHEN avg_duration < 0 THEN 1 ELSE 0 END) AS negative_duration_rows,
          SUM(CASE WHEN avg_distance < 0 THEN 1 ELSE 0 END) AS negative_distance_rows,
          SUM(CASE WHEN ds IS NULL OR o_geoid_100 IS NULL OR park_seq IS NULL OR trip_cnt IS NULL THEN 1 ELSE 0 END)
            AS required_null_rows,
          SUM(CASE WHEN avg_duration IS NULL THEN 1 ELSE 0 END) AS null_duration_rows,
          SUM(CASE WHEN avg_distance IS NULL THEN 1 ELSE 0 END) AS null_distance_rows
        FROM {final_sql}
        """
    ).fetchone()

    print("Checking duplicate final keys...", flush=True)
    duplicate_key_groups = scalar(
        con,
        f"""
        SELECT COUNT(*)
        FROM (
          SELECT ds, o_geoid_100, park_seq, COUNT(*) AS n
          FROM {final_sql}
          GROUP BY ds, o_geoid_100, park_seq
          HAVING COUNT(*) > 1
        )
        """,
    )

    print("Checking part-file totals...", flush=True)
    part_stats = con.execute(
        f"""
        SELECT
          COUNT(*) AS part_row_count,
          SUM(weighted_trip_cnt) AS part_total_trip_cnt,
          SUM(CASE WHEN weighted_trip_cnt < 0 THEN 1 ELSE 0 END) AS negative_weighted_trip_rows
        FROM {parts_sql}
        """
    ).fetchone()

    print("Checking exact sample-key reconciliation...", flush=True)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE sample_keys AS
        SELECT DISTINCT ds, o_geoid_100, park_seq
        FROM {final_sql}
        USING SAMPLE reservoir(1000 ROWS)
        """
    )
    sample_key_count = scalar(con, "SELECT COUNT(*) FROM sample_keys")
    sample_mismatches, sample_compared, sample_max_abs_diff = con.execute(
        f"""
        WITH final_sample AS (
          SELECT f.ds, f.o_geoid_100, f.park_seq, SUM(f.trip_cnt) AS trip_cnt
          FROM {final_sql} f
          INNER JOIN sample_keys k USING (ds, o_geoid_100, park_seq)
          GROUP BY f.ds, f.o_geoid_100, f.park_seq
        ),
        part_sample AS (
          SELECT p.ds, p.o_geoid_100, p.park_seq, SUM(p.weighted_trip_cnt) AS trip_cnt
          FROM {parts_sql} p
          INNER JOIN sample_keys k USING (ds, o_geoid_100, park_seq)
          GROUP BY p.ds, p.o_geoid_100, p.park_seq
        )
        SELECT COUNT(*)
          FILTER (WHERE abs(coalesce(f.trip_cnt, 0) - coalesce(p.trip_cnt, 0)) > 1e-6) AS mismatches,
          COUNT(*) AS compared,
          MAX(abs(coalesce(f.trip_cnt, 0) - coalesce(p.trip_cnt, 0))) AS max_abs_diff
        FROM final_sample f
        FULL OUTER JOIN part_sample p USING (ds, o_geoid_100, park_seq)
        """
    ).fetchone()

    total_trip_diff = float(final_stats[6] or 0) - float(part_stats[1] or 0)

    lines = [
        "# Final Land-To-Park Output Validation",
        "",
        f"- Final file: `{args.final_file}`",
        f"- Final file size: {args.final_file.stat().st_size:,} bytes",
        f"- Part files: {len(part_files):,}",
        f"- Part directory: `{args.parts_dir}`",
        "",
        "## Final File Stats",
        "",
        f"- Rows: {final_stats[0]:,}",
        f"- Dates: {final_stats[1]:,}",
        f"- Date range: {final_stats[2]} - {final_stats[3]}",
        f"- Origins: {final_stats[4]:,}",
        f"- Parks by `park_seq`: {final_stats[5]:,}",
        f"- Total `trip_cnt`: {float(final_stats[6]):,.6f}",
        f"- Duplicate `(ds,o_geoid_100,park_seq)` groups: {duplicate_key_groups:,}",
        f"- Required-key/null trip rows: {int(final_stats[10] or 0):,}",
        f"- Negative `trip_cnt` rows: {int(final_stats[7] or 0):,}",
        f"- Negative `avg_duration` rows: {int(final_stats[8] or 0):,}",
        f"- Negative `avg_distance` rows: {int(final_stats[9] or 0):,}",
        f"- Null `avg_duration` rows: {int(final_stats[11] or 0):,}",
        f"- Null `avg_distance` rows: {int(final_stats[12] or 0):,}",
        "",
        "## Reconciliation Against Parts",
        "",
        f"- Part rows before global reduce: {part_stats[0]:,}",
        f"- Part total `weighted_trip_cnt`: {float(part_stats[1]):,.6f}",
        f"- Final minus part trip total: {total_trip_diff:,.9f}",
        f"- Negative part weighted trip rows: {int(part_stats[2] or 0):,}",
        f"- Sample keys selected: {sample_key_count:,}",
        f"- Sample keys compared against parts: {sample_compared:,}",
        f"- Sample key mismatches against parts: {sample_mismatches:,}",
        f"- Sample max absolute trip diff: {float(sample_max_abs_diff or 0):,.9f}",
        "",
    ]
    args.report.write_text("\n".join(lines), encoding="utf-8")
    con.close()
    print(f"Validation report written to {args.report}", flush=True)


# Model fact and dimension checks

def safe_int(value: object) -> int:
    if value is None:
        return 0
    try:
        if isinstance(value, float) and math.isnan(value):
            return 0
        return int(value)
    except (TypeError, ValueError):
        return 0


def safe_float(value: object) -> float:
    if value is None:
        return 0.0
    try:
        if isinstance(value, float) and math.isnan(value):
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _parse_audit_model_outputs_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write QC summary for model outputs.")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--unit-fact", type=Path, default=None)
    parser.add_argument("--wide-table", type=Path, default=None)
    parser.add_argument("--grid-to-unit", type=Path, default=None)
    parser.add_argument("--park-features", type=Path, default=None)
    parser.add_argument("--unit-features", type=Path, default=None)
    parser.add_argument("--weather", type=Path, default=None)
    parser.add_argument("--distance", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def audit_model_outputs(argv=None) -> None:
    args = _parse_audit_model_outputs_args(argv)
    outputs = args.base_dir / "outputs"
    qc = args.base_dir / "qc"
    args.unit_fact = args.unit_fact or outputs / "model_fact_unit_to_park_daily.parquet"
    args.wide_table = args.wide_table or outputs / "model_unit_to_park_daily_features.parquet"
    args.grid_to_unit = args.grid_to_unit or outputs / "grid_to_unit_100m.csv"
    args.park_features = args.park_features or outputs / "park_model_features.csv"
    args.unit_features = args.unit_features or outputs / "unit_model_features.csv"
    args.weather = args.weather or outputs / "weather" / "park_weather_daily.csv"
    if args.distance is None:
        od_distance = outputs / "unit_park_od_distance.parquet"
        args.distance = od_distance if od_distance.exists() else outputs / "unit_park_distance.parquet"
    args.output = args.output or qc / "model_outputs_qc.md"
    args.output.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    lines = ["# Model Outputs QC", ""]
    if args.grid_to_unit.exists():
        weight = pd.read_csv(args.grid_to_unit, usecols=["o_geoid_100", "unit_weight"], dtype={"o_geoid_100": "string"})
        sums = weight.groupby("o_geoid_100")["unit_weight"].sum()
        lines += [
            "## Grid To Unit Mapping",
            "",
            f"- Mapping rows: {len(weight):,}",
            f"- Origin grids: {sums.size:,}",
            f"- Weight sum min/max: {sums.min():.8f} / {sums.max():.8f}",
            f"- Origins with |weight_sum - 1| > 0.001: {int((sums.sub(1).abs() > 0.001).sum()):,}",
            "",
        ]
    if args.unit_fact.exists():
        stats = con.execute(
            f"""
            SELECT
              COUNT(*) AS rows,
              COUNT(DISTINCT date) AS dates,
              COUNT(DISTINCT unit_id) AS units,
              COUNT(DISTINCT park_seq) AS parks,
              SUM(daily_flow_count) AS total_flow,
              SUM(CASE WHEN daily_flow_count < 0 THEN 1 ELSE 0 END) AS negative_flow_rows
            FROM parquet_scan('{args.unit_fact.as_posix()}')
            """
        ).df().iloc[0]
        dup = con.execute(
            f"""
            SELECT COUNT(*) FROM (
              SELECT date, unit_id, park_seq, COUNT(*) n
              FROM parquet_scan('{args.unit_fact.as_posix()}')
              GROUP BY date, unit_id, park_seq
              HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]
        lines += [
            "## Unit Fact",
            "",
            f"- Rows: {safe_int(stats['rows']):,}",
            f"- Dates / units / parks: {safe_int(stats['dates']):,} / {safe_int(stats['units']):,} / {safe_int(stats['parks']):,}",
            f"- Total flow: {safe_float(stats['total_flow']):,.6f}",
            f"- Duplicate `(date,unit_id,park_seq)` groups: {dup:,}",
            f"- Negative flow rows: {safe_int(stats['negative_flow_rows']):,}",
            "",
        ]
    for label, path, key in [
        ("Park Features", args.park_features, "park_seq"),
        ("Unit Features", args.unit_features, "unit_id"),
    ]:
        if path.exists():
            df = pd.read_csv(path, nrows=100000)
            lines += [
                f"## {label}",
                "",
                f"- Rows: {len(df):,}",
                f"- Columns: {len(df.columns):,}",
                f"- Duplicate `{key}` rows in preview/full small table: {int(df.duplicated(key).sum()) if key in df.columns else 'missing key'}",
                "",
            ]
    if args.weather.exists():
        weather = pd.read_csv(
            args.weather,
            usecols=[
                "date",
                "park_seq",
                "weather_weather_code",
                "weather_imputed_from_nearest_grid",
                "weather_grid_id",
            ],
        )
        lines += [
            "## Park Weather Daily",
            "",
            f"- Rows: {len(weather):,}",
            f"- Dates / parks / weather grids: {weather['date'].nunique():,} / {weather['park_seq'].nunique():,} / {weather['weather_grid_id'].nunique():,}",
            f"- Null weather code rows: {int(weather['weather_weather_code'].isna().sum()):,}",
            f"- Imputed park-day rows: {int(weather['weather_imputed_from_nearest_grid'].fillna(0).sum()):,}",
            f"- Imputed weather grids: {weather.loc[weather['weather_imputed_from_nearest_grid'].fillna(0).eq(1), 'weather_grid_id'].nunique():,}",
            "",
        ]
    if args.distance.exists():
        distance_columns = con.execute(
            f"DESCRIBE SELECT * FROM parquet_scan('{args.distance.as_posix()}')"
        ).df()["column_name"].tolist()
        osm_checks = ""
        if "osm_network_distance_km" in distance_columns:
            osm_stats = con.execute(
                f"""
                SELECT
                  SUM(CASE WHEN euclidean_centroid_distance_km IS NULL THEN 1 ELSE 0 END) AS null_euclidean,
                  SUM(CASE WHEN osm_route_available THEN 1 ELSE 0 END) AS route_available,
                  SUM(CASE WHEN NOT osm_route_available THEN 1 ELSE 0 END) AS route_unavailable,
                  SUM(CASE WHEN osm_network_distance_km < 0 THEN 1 ELSE 0 END) AS negative_osm,
                  SUM(CASE WHEN osm_network_type='walk' THEN 1 ELSE 0 END) AS walk_rows,
                  SUM(CASE WHEN osm_network_type='drive' THEN 1 ELSE 0 END) AS drive_rows,
                  SUM(CASE WHEN osm_directed_route_available THEN 1 ELSE 0 END) AS directed_available,
                  SUM(CASE WHEN NOT osm_directed_route_available THEN 1 ELSE 0 END) AS directed_unavailable,
                  SUM(CASE WHEN osm_route_fallback='undirected_same_network' THEN 1 ELSE 0 END) AS undirected_fallback_rows
                FROM parquet_scan('{args.distance.as_posix()}')
                """
            ).df().iloc[0]
            osm_checks = (
                f"- Null Euclidean centroid distance rows: {safe_int(osm_stats['null_euclidean']):,}\n"
                f"- Selected OSM walk/drive rows: {safe_int(osm_stats['walk_rows']):,} / "
                f"{safe_int(osm_stats['drive_rows']):,}\n"
                f"- OSM route available/unavailable rows: {safe_int(osm_stats['route_available']):,} / "
                f"{safe_int(osm_stats['route_unavailable']):,}\n"
                f"- OSM directed route available/unavailable rows: {safe_int(osm_stats['directed_available']):,} / "
                f"{safe_int(osm_stats['directed_unavailable']):,}\n"
                f"- OSM undirected fallback rows: {safe_int(osm_stats['undirected_fallback_rows']):,}\n"
                f"- Negative OSM distance rows: {safe_int(osm_stats['negative_osm']):,}\n"
            )
        elif "osm_drive_distance_km" in distance_columns:
            osm_stats = con.execute(
                f"""
                SELECT
                  SUM(CASE WHEN euclidean_centroid_distance_km IS NULL THEN 1 ELSE 0 END) AS null_euclidean,
                  SUM(CASE WHEN osm_route_available THEN 1 ELSE 0 END) AS route_available,
                  SUM(CASE WHEN NOT osm_route_available THEN 1 ELSE 0 END) AS route_unavailable,
                  SUM(CASE WHEN osm_drive_distance_km < 0 THEN 1 ELSE 0 END) AS negative_osm
                FROM parquet_scan('{args.distance.as_posix()}')
                """
            ).df().iloc[0]
            osm_checks = (
                f"- Null Euclidean centroid distance rows: {safe_int(osm_stats['null_euclidean']):,}\n"
                f"- OSM drive route available/unavailable rows: {safe_int(osm_stats['route_available']):,} / "
                f"{safe_int(osm_stats['route_unavailable']):,}\n"
                f"- Negative OSM drive distance rows: {safe_int(osm_stats['negative_osm']):,}\n"
            )
        distance_stats = con.execute(
            f"""
            SELECT COUNT(*) AS rows,
                   COUNT(DISTINCT unit_id) AS units,
                   COUNT(DISTINCT park_seq) AS parks,
                   COUNT(*) - COUNT(DISTINCT (unit_id, park_seq)) AS duplicate_rows,
                   SUM(CASE WHEN distance_km IS NULL THEN 1 ELSE 0 END) AS null_distance,
                   SUM(CASE WHEN distance_km < 0 THEN 1 ELSE 0 END) AS negative_distance
            FROM parquet_scan('{args.distance.as_posix()}')
            """
        ).df().iloc[0]
        lines += [
            "## Unit Park Distance",
            "",
            f"- File: `{args.distance}`",
            f"- Rows: {safe_int(distance_stats['rows']):,}",
            f"- Units / parks: {safe_int(distance_stats['units']):,} / {safe_int(distance_stats['parks']):,}",
            f"- Duplicate pair rows: {safe_int(distance_stats['duplicate_rows']):,}",
            f"- Null / negative direct distance rows: {safe_int(distance_stats['null_distance']):,} / {safe_int(distance_stats['negative_distance']):,}",
            osm_checks.rstrip(),
            "",
        ]
    if args.wide_table.exists():
        columns = con.execute(
            f"DESCRIBE SELECT * FROM parquet_scan('{args.wide_table.as_posix()}')"
        ).df()["column_name"].tolist()
        weather_checks = ""
        if "weather_weather_code" in columns:
            weather_stats = con.execute(
                f"""
                SELECT
                  SUM(CASE WHEN weather_weather_code IS NULL THEN 1 ELSE 0 END) AS null_weather_code_rows,
                  SUM(CASE WHEN weather_imputed_from_nearest_grid=1 THEN 1 ELSE 0 END) AS imputed_fact_rows,
                  COUNT(DISTINCT CASE WHEN weather_imputed_from_nearest_grid=1 THEN park_seq END) AS imputed_parks
                FROM parquet_scan('{args.wide_table.as_posix()}')
                """
            ).df().iloc[0]
            weather_checks = (
                f"- Null weather code rows in wide table: {safe_int(weather_stats['null_weather_code_rows']):,}\n"
                f"- Imputed fact rows in wide table: {safe_int(weather_stats['imputed_fact_rows']):,}\n"
                f"- Parks with imputed weather in wide table: {safe_int(weather_stats['imputed_parks']):,}\n"
            )
        stats = con.execute(
            f"""
            SELECT COUNT(*) AS rows, COUNT(DISTINCT date) AS dates,
                   COUNT(DISTINCT unit_id) AS units, COUNT(DISTINCT park_seq) AS parks,
                   SUM(daily_flow_count) AS total_flow
            FROM parquet_scan('{args.wide_table.as_posix()}')
            """
        ).df().iloc[0]
        lines += [
            "## Final Wide Table",
            "",
            f"- Rows: {safe_int(stats['rows']):,}",
            f"- Dates / units / parks: {safe_int(stats['dates']):,} / {safe_int(stats['units']):,} / {safe_int(stats['parks']):,}",
            f"- Total flow: {safe_float(stats['total_flow']):,.6f}",
            weather_checks.rstrip(),
            "",
        ]
    con.close()
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.output}")


# Null and zero semantics audit

STALE_PARK_COLUMNS = [
    "park_total_pop_total",
    "park_total_pop_mean",
    "park_age0_14_mean",
    "park_age15_59_mean",
    "park_age60_64_mean",
    "park_age65above_mean",
]


def _parse_audit_null_zero_semantics_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit NULL and zero semantics in model attributes.")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--details-output", type=Path, default=None)
    return parser.parse_args(argv)


def _resolve_audit_null_zero_semantics_paths(args: argparse.Namespace) -> argparse.Namespace:
    args.output = args.output or args.base_dir / "qc" / "null_zero_semantics_audit.md"
    args.details_output = args.details_output or args.base_dir / "qc" / "null_zero_semantics_audit.csv"
    return args


def numeric_summary(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    rows = []
    for col in df.select_dtypes(include=[np.number, "bool"]).columns:
        series = df[col]
        semantic = classify_zero_semantics(table_name, col)
        rows.append(
            {
                "table": table_name,
                "column": col,
                "zero_semantics": semantic,
                "rows": len(df),
                "null_rows": int(series.isna().sum()),
                "zero_rows": int((series == 0).sum()),
                "min": float(series.min(skipna=True)) if series.notna().any() else np.nan,
                "max": float(series.max(skipna=True)) if series.notna().any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def parquet_numeric_summary(con: duckdb.DuckDBPyConnection, path: Path, table_name: str) -> pd.DataFrame:
    schema = con.execute(
        f"DESCRIBE SELECT * FROM parquet_scan('{path.as_posix()}')"
    ).df()
    rows = []
    for _, row in schema.iterrows():
        col = row["column_name"]
        col_type = str(row["column_type"]).upper()
        if not any(token in col_type for token in ["DOUBLE", "BIGINT", "INTEGER", "BOOLEAN"]):
            continue
        ident = '"' + col.replace('"', '""') + '"'
        stats = con.execute(
            f"""
            SELECT
              COUNT(*) AS rows,
              SUM(CASE WHEN {ident} IS NULL THEN 1 ELSE 0 END) AS null_rows,
              SUM(CASE WHEN {ident}=0 THEN 1 ELSE 0 END) AS zero_rows,
              MIN({ident}) AS min_value,
              MAX({ident}) AS max_value
            FROM parquet_scan('{path.as_posix()}')
            """
        ).df().iloc[0]
        rows.append(
            {
                "table": table_name,
                "column": col,
                "zero_semantics": classify_zero_semantics(table_name, col),
                "rows": int(stats["rows"]),
                "null_rows": int(stats["null_rows"]),
                "zero_rows": int(stats["zero_rows"]),
                "min": stats["min_value"],
                "max": stats["max_value"],
            }
        )
    return pd.DataFrame(rows)


def classify_zero_semantics(table_name: str, column: str) -> str:
    col = column.lower()
    if col in {"park_seq", "ds", "ds_1", "month", "day", "day_of_week_numeric"} or col.endswith("_encoded"):
        return "identifier_or_code_zero_not_missing"
    if any(token in col for token in ["flag", "is_", "available", "inside_park", "imputed_from"]):
        return "boolean_or_indicator_zero_false"
    if any(token in col for token in ["poi", "bus", "metro", "count", "pixel_count"]):
        return "count_zero_valid_absence"
    if "lulc" in col and any(token in col for token in ["_m2", "_ratio"]):
        return "composition_zero_valid_absence"
    if any(token in col for token in ["precipitation", "rain", "snowfall", "sunshine_duration", "cloud_cover"]):
        return "weather_zero_valid_measurement"
    if "weather_code" in col or "wind_direction" in col:
        return "weather_code_zero_valid_measurement"
    if any(token in col for token in ["temperature", "pressure", "humidity", "wind_speed", "wind_gusts", "radiation", "evapotranspiration", "daylight"]):
        return "weather_zero_valid_measurement_missing_must_be_null"
    if "duration" in col:
        return "duration_zero_valid_but_missing_must_be_null"
    if "house_price" in col or "price" in col:
        return "missing_must_be_null_zero_suspicious"
    if "distance" in col or col.endswith("_km") or col.endswith("_m"):
        return "distance_zero_valid_but_missing_must_be_null"
    if "pop" in col or "age" in col or "density" in col:
        return "population_zero_accepted_as_zero_or_unpopulated"
    if "ratio" in col or "mix" in col or "pct_" in col or "robust_z" in col:
        return "derived_zero_valid_missing_must_be_null"
    if any(token in col for token in ["area", "radius", "lon", "lat"]):
        return "geometry_measure_zero_suspicious_unless_coordinate"
    return "review"


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def pass_fail(condition: bool) -> str:
    return "PASS" if condition else "FAIL"


def audit_null_zero_semantics(argv=None) -> None:
    args = _resolve_audit_null_zero_semantics_paths(_parse_audit_null_zero_semantics_args(argv))
    outputs = args.base_dir / "outputs"
    qc = args.base_dir / "qc"
    qc.mkdir(parents=True, exist_ok=True)

    unit = read_csv(outputs / "unit_model_features.csv")
    park = read_csv(outputs / "park_model_features.csv")
    date = read_csv(outputs / "date_features.csv")
    weather = read_csv(outputs / "weather" / "park_weather_daily.csv")
    con = duckdb.connect()
    distance = outputs / "unit_park_od_distance.parquet"
    fact = outputs / "model_fact_unit_to_park_daily.parquet"
    wide = outputs / "model_unit_to_park_daily_features.parquet"
    summaries = [
        numeric_summary(unit, "unit_model_features"),
        numeric_summary(park, "park_model_features"),
        numeric_summary(date, "date_features"),
        numeric_summary(weather, "park_weather_daily"),
        parquet_numeric_summary(con, fact, "model_fact_unit_to_park_daily"),
        parquet_numeric_summary(con, distance, "unit_park_od_distance"),
    ]
    distance_stats = con.execute(
        f"""
        SELECT
          COUNT(*) AS rows,
          COUNT(DISTINCT (unit_id, park_seq)) AS unique_pairs,
          SUM(CASE WHEN euclidean_centroid_distance_km IS NULL THEN 1 ELSE 0 END) AS null_euclidean_centroid,
          SUM(CASE WHEN euclidean_boundary_distance_km IS NULL THEN 1 ELSE 0 END) AS null_euclidean_boundary,
          SUM(CASE WHEN osm_network_distance_km IS NULL THEN 1 ELSE 0 END) AS null_osm_network,
          SUM(CASE WHEN osm_network_distance_with_snap_km IS NULL THEN 1 ELSE 0 END) AS null_osm_network_with_snap,
          SUM(CASE WHEN distance_km < 0 OR euclidean_centroid_distance_km < 0 OR osm_network_distance_km < 0 THEN 1 ELSE 0 END) AS negative_distance_rows
        FROM parquet_scan('{distance.as_posix()}')
        """
    ).df().iloc[0]
    fact_stats = con.execute(
        f"""
        SELECT
          COUNT(*) AS rows,
          SUM(CASE WHEN daily_flow_count IS NULL THEN 1 ELSE 0 END) AS null_flow,
          SUM(CASE WHEN daily_flow_count = 0 THEN 1 ELSE 0 END) AS zero_flow,
          SUM(CASE WHEN avg_duration IS NULL THEN 1 ELSE 0 END) AS null_duration,
          SUM(CASE WHEN avg_duration = 0 THEN 1 ELSE 0 END) AS zero_duration,
          SUM(CASE WHEN avg_distance IS NULL THEN 1 ELSE 0 END) AS null_avg_distance,
          SUM(CASE WHEN avg_distance = 0 THEN 1 ELSE 0 END) AS zero_avg_distance
        FROM parquet_scan('{fact.as_posix()}')
        """
    ).df().iloc[0]

    wide_columns = con.execute(
        f"DESCRIBE SELECT * FROM parquet_scan('{wide.as_posix()}')"
    ).df()["column_name"].tolist()
    stale_in_wide = [col for col in STALE_PARK_COLUMNS if col in wide_columns]
    wide_stats = con.execute(
        f"""
        SELECT
          COUNT(*) AS rows,
          SUM(CASE WHEN euclidean_centroid_distance_km IS NULL THEN 1 ELSE 0 END) AS wide_null_euclidean_centroid,
          SUM(CASE WHEN osm_network_distance_km IS NULL THEN 1 ELSE 0 END) AS wide_null_osm_network,
          SUM(CASE WHEN house_price_2025_equivalent IS NULL THEN 1 ELSE 0 END) AS wide_null_house_price,
          SUM(CASE WHEN house_price_2025_equivalent = 0 THEN 1 ELSE 0 END) AS wide_zero_house_price
        FROM parquet_scan('{wide.as_posix()}')
        """
    ).df().iloc[0]
    con.close()

    details = pd.concat(summaries, ignore_index=True)
    details.to_csv(args.details_output, index=False, encoding="utf-8")
    suspicious_zero = details[
        details["zero_semantics"].eq("missing_must_be_null_zero_suspicious")
        & details["zero_rows"].gt(0)
    ]
    review_zero = details[
        details["zero_semantics"].eq("review")
        & details["zero_rows"].gt(0)
    ]

    checks = []
    checks.append(
        (
            "stale_park_population_columns_absent",
            pass_fail(not any(col in park.columns for col in STALE_PARK_COLUMNS) and not stale_in_wide),
            f"park_features={ [col for col in STALE_PARK_COLUMNS if col in park.columns] }; wide={stale_in_wide}",
        )
    )
    ratio_cols = [col for col in park.columns if col.startswith("buffer_age") and col.endswith("_ratio")]
    ratio_bad = {
        col: int(((park[col] < 0) | (park[col] > 1)).sum())
        for col in ratio_cols
        if col in park.columns
    }
    checks.append(
        (
            "buffer_population_ratios_within_0_1",
            pass_fail(sum(ratio_bad.values()) == 0),
            str(ratio_bad),
        )
    )
    checks.append(
        (
            "distance_table_no_missing_or_negative_distance",
            pass_fail(
                int(distance_stats["null_euclidean_centroid"]) == 0
                and int(distance_stats["null_euclidean_boundary"]) == 0
                and int(distance_stats["null_osm_network"]) == 0
                and int(distance_stats["null_osm_network_with_snap"]) == 0
                and int(distance_stats["negative_distance_rows"]) == 0
            ),
            distance_stats.to_dict(),
        )
    )
    checks.append(
        (
            "house_price_missing_preserved_as_null_not_zero",
            pass_fail(
                int((unit["house_price_2025_equivalent"] == 0).sum()) == 0
                and int(wide_stats["wide_zero_house_price"]) == 0
            ),
            {
                "unit_null_house_price": int(unit["house_price_2025_equivalent"].isna().sum()),
                "wide_null_house_price": int(wide_stats["wide_null_house_price"]),
            },
        )
    )
    checks.append(
        (
            "weather_no_missing_weather_code",
            pass_fail(int(weather["weather_weather_code"].isna().sum()) == 0),
            {
                "weather_rows": len(weather),
                "zero_imputed_rows": int((weather["weather_imputed_from_nearest_grid"] == 0).sum()),
            },
        )
    )
    unit_zero_pop = unit["unit_pop_total"].eq(0)
    unit_ratio_cols = ["unit_age0_14_ratio", "unit_age15_59_ratio", "unit_age60_64_ratio", "unit_age65above_ratio"]
    zero_pop_ratio_non_null = int(unit.loc[unit_zero_pop, unit_ratio_cols].notna().sum().sum())
    checks.append(
        (
            "population_zero_kept_with_ratio_null",
            pass_fail(zero_pop_ratio_non_null == 0),
            {
                "unit_zero_population_rows": int(unit_zero_pop.sum()),
                "zero_population_non_null_ratio_cells": zero_pop_ratio_non_null,
            },
        )
    )
    checks.append(
        (
            "fact_zero_and_null_distinguished",
            pass_fail(
                int(fact_stats["zero_flow"]) == 0
                and int(fact_stats["null_flow"]) == 0
                and int(fact_stats["null_duration"]) > 0
                and int(fact_stats["zero_duration"]) > 0
                and int(fact_stats["zero_avg_distance"]) > 0
            ),
            fact_stats.to_dict(),
        )
    )
    checks.append(
        (
            "wide_distance_join_complete",
            pass_fail(
                int(wide_stats["wide_null_euclidean_centroid"]) == 0
                and int(wide_stats["wide_null_osm_network"]) == 0
            ),
            wide_stats.to_dict(),
        )
    )
    checks.append(
        (
            "missing_must_be_null_columns_have_no_zero_values",
            pass_fail(suspicious_zero.empty),
            suspicious_zero[["table", "column", "zero_rows"]].to_dict("records"),
        )
    )
    checks.append(
        (
            "unclassified_zero_columns_reviewed",
            pass_fail(review_zero.empty),
            review_zero[["table", "column", "zero_rows"]].to_dict("records"),
        )
    )

    semantic_counts = (
        details.groupby("zero_semantics")
        .agg(columns=("column", "count"), columns_with_zero=("zero_rows", lambda s: int((s > 0).sum())))
        .reset_index()
        .sort_values("zero_semantics")
    )

    lines = [
        "# NULL / Zero Semantics Audit",
        "",
        "This audit distinguishes real structural zeros from missing values that must remain NULL.",
        "",
        "## Checks",
        "",
        "| Check | Status | Detail |",
        "| --- | --- | --- |",
    ]
    for name, status, detail in checks:
        lines.append(f"| `{name}` | {status} | `{detail}` |")
    lines += [
        "",
        "## Field Classification Summary",
        "",
        "| Zero semantics | Columns | Columns with zero values |",
        "| --- | ---: | ---: |",
    ]
    for _, row in semantic_counts.iterrows():
        lines.append(
            f"| `{row['zero_semantics']}` | {int(row['columns']):,} | {int(row['columns_with_zero']):,} |"
        )
    lines += [
        "",
        "## Zero Semantics",
        "",
        "- POI, bus, metro, LULC class area/count, precipitation/rain/snow, weather imputation flags, and inside-park distance zero are structural zeros.",
        "- House price, population missingness, weather measurements, and route distances are not encoded as zero when missing.",
        "- Unit population zeros are retained as raster-observed zero residents; unit population ratio fields stay NULL where total population is zero.",
        "- Fact `avg_duration` and `avg_distance` preserve source zeros separately from NULL values; missing/invalid duration remains NULL.",
        "",
        f"Detailed numeric summary: `{args.details_output}`",
        "",
    ]
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.output}")
    print(f"Wrote {args.details_output}")
