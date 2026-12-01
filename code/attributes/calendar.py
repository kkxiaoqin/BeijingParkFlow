"""Classify study dates, flag visitation anomalies and build calendar features."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from _common import BASE_DIR


# Daily flow summaries, day types and anomaly flags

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


WEEKDAY_CN = {
    0: "周一",
    1: "周二",
    2: "周三",
    3: "周四",
    4: "周五",
    5: "周六",
    6: "周日",
}


HOLIDAY_PERIODS = [
    ("2025-05-01", "2025-05-05", "劳动节"),
    ("2025-05-31", "2025-06-02", "端午节"),
    ("2025-10-01", "2025-10-08", "国庆节/中秋节"),
    ("2026-01-01", "2026-01-03", "元旦"),
    ("2026-02-16", "2026-02-23", "春节"),
    ("2026-04-04", "2026-04-06", "清明节"),
    ("2026-05-01", "2026-05-05", "劳动节"),
]


ADJUSTED_WORKDAYS = {
    "2025-04-27": "劳动节调休上班",
    "2025-09-28": "国庆/中秋调休上班",
    "2025-10-11": "国庆/中秋调休上班",
    "2026-01-04": "元旦调休上班",
    "2026-02-14": "春节调休上班",
    "2026-02-28": "春节调休上班",
    "2026-04-26": "劳动节调休上班",
}


def _parse_summarize_daily_calendar_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build daily OD totals with China calendar labels and anomaly flags.")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--summary-output", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--database", type=Path, default=None)
    parser.add_argument("--temp-dir", type=Path, default=None)
    parser.add_argument("--memory-limit", default="120GB")
    parser.add_argument("--threads", type=int, default=16)
    return parser.parse_args(argv)


def _resolve_summarize_daily_calendar_paths(args: argparse.Namespace) -> argparse.Namespace:
    outputs = args.base_dir / "outputs"
    qc = args.base_dir / "qc"
    args.input = args.input or outputs / "land_to_park_daily.csv"
    args.output = args.output or qc / "daily_date_type_od_anomaly.csv"
    args.summary_output = args.summary_output or qc / "daily_date_type_od_anomaly_summary.csv"
    args.report = args.report or qc / "daily_date_type_od_anomaly_report.md"
    args.database = args.database or outputs / "daily_date_type_anomaly.duckdb"
    args.temp_dir = args.temp_dir or outputs / "duckdb_daily_tmp"
    return args


def date_range(start: str, end: str) -> list[date]:
    s = date.fromisoformat(start)
    e = date.fromisoformat(end)
    out = []
    cur = s
    while cur <= e:
        out.append(cur)
        cur += timedelta(days=1)
    return out


def holiday_lookup() -> dict[date, str]:
    lookup: dict[date, str] = {}
    for start, end, name in HOLIDAY_PERIODS:
        for d in date_range(start, end):
            lookup[d] = name
    return lookup


def build_calendar(dates: pd.Series) -> pd.DataFrame:
    holidays = holiday_lookup()
    adjusted = {date.fromisoformat(k): v for k, v in ADJUSTED_WORKDAYS.items()}
    rows = []
    for ds in sorted(dates.astype(str).unique()):
        d = date(int(ds[:4]), int(ds[4:6]), int(ds[6:8]))
        is_weekend = d.weekday() >= 5
        holiday_name = holidays.get(d, "")
        is_official_holiday = bool(holiday_name)
        is_spring_festival = holiday_name == "春节"
        is_adjusted_workday = d in adjusted

        if is_spring_festival:
            date_type = "spring_festival"
            date_type_cn = "春节"
        elif is_official_holiday:
            date_type = "holiday"
            date_type_cn = "节假日"
        elif is_adjusted_workday:
            date_type = "workday"
            date_type_cn = "工作日"
        elif is_weekend:
            date_type = "rest_day"
            date_type_cn = "休息日"
        else:
            date_type = "workday"
            date_type_cn = "工作日"

        rows.append(
            {
                "ds": ds,
                "date": d.isoformat(),
                "weekday": d.weekday() + 1,
                "weekday_cn": WEEKDAY_CN[d.weekday()],
                "is_weekend": is_weekend,
                "is_official_holiday": is_official_holiday,
                "is_spring_festival": is_spring_festival,
                "is_adjusted_workday": is_adjusted_workday,
                "holiday_name": holiday_name,
                "adjusted_workday_note": adjusted.get(d, ""),
                "date_type": date_type,
                "date_type_cn": date_type_cn,
            }
        )
    return pd.DataFrame(rows)


def add_anomaly_flags(df: pd.DataFrame) -> pd.DataFrame:
    pieces = []
    for date_type, group in df.groupby("date_type", sort=False):
        g = group.copy()
        x = g["total_trip_cnt"].astype(float)
        q1 = x.quantile(0.25)
        q3 = x.quantile(0.75)
        iqr = q3 - q1
        median = x.median()
        mean = x.mean()
        std = x.std(ddof=1) if len(x) > 1 else 0.0
        mad = (x - median).abs().median()
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        if mad > 0:
            robust_z = (x - median) / (1.4826 * mad)
        elif std and std > 0:
            robust_z = (x - mean) / std
        else:
            robust_z = pd.Series([0.0] * len(g), index=g.index)

        g["category_n"] = len(g)
        g["category_mean"] = mean
        g["category_median"] = median
        g["category_std"] = std
        g["category_q1"] = q1
        g["category_q3"] = q3
        g["category_iqr"] = iqr
        g["category_mad"] = mad
        g["iqr_lower"] = lower
        g["iqr_upper"] = upper
        g["robust_z"] = robust_z
        g["pct_vs_category_median"] = (x / median - 1.0) if median else np.nan

        iqr_outlier = (x < lower) | (x > upper)
        robust_outlier = robust_z.abs() >= 3.5
        g["anomaly_flag"] = iqr_outlier | robust_outlier
        g["anomaly_direction"] = ""
        g.loc[g["anomaly_flag"] & (x > median), "anomaly_direction"] = "high"
        g.loc[g["anomaly_flag"] & (x < median), "anomaly_direction"] = "low"
        g["anomaly_method"] = ""
        g.loc[iqr_outlier & robust_outlier, "anomaly_method"] = "iqr+robust_z"
        g.loc[iqr_outlier & ~robust_outlier, "anomaly_method"] = "iqr"
        g.loc[~iqr_outlier & robust_outlier, "anomaly_method"] = "robust_z"
        g["anomaly_reason"] = ""
        g.loc[g["anomaly_flag"], "anomaly_reason"] = (
            "同日期类型内 total_trip_cnt 超出 IQR 或 robust_z 阈值"
        )
        pieces.append(g)
    return pd.concat(pieces, ignore_index=True).sort_values("ds").reset_index(drop=True)


def summarize_daily_calendar(argv=None) -> None:
    args = _resolve_summarize_daily_calendar_paths(_parse_summarize_daily_calendar_args(argv))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.temp_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(args.database))
    con.execute(f"SET temp_directory='{args.temp_dir.as_posix()}'")
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET threads={args.threads}")
    con.execute("SET preserve_insertion_order=false")

    final_sql = f"read_csv('{args.input.as_posix()}', header=true, {FINAL_COLUMNS})"
    print("Aggregating daily totals...", flush=True)
    daily = con.execute(
        f"""
        SELECT
          ds,
          SUM(trip_cnt) AS total_trip_cnt,
          COUNT(*) AS od_park_rows,
          COUNT(DISTINCT o_geoid_100) AS origin_count,
          COUNT(DISTINCT park_seq) AS park_count,
          AVG(avg_duration) AS simple_avg_duration,
          AVG(avg_distance) AS simple_avg_distance,
          SUM(CASE WHEN avg_duration IS NULL THEN 1 ELSE 0 END) AS null_duration_rows
        FROM {final_sql}
        GROUP BY ds
        ORDER BY ds
        """
    ).df()
    con.close()

    calendar = build_calendar(daily["ds"])
    out = calendar.merge(daily, on="ds", how="left")
    out = add_anomaly_flags(out)

    summary = (
        out.groupby(["date_type", "date_type_cn"], dropna=False)
        .agg(
            n_days=("ds", "count"),
            total_trip_cnt=("total_trip_cnt", "sum"),
            mean_trip_cnt=("total_trip_cnt", "mean"),
            median_trip_cnt=("total_trip_cnt", "median"),
            min_trip_cnt=("total_trip_cnt", "min"),
            max_trip_cnt=("total_trip_cnt", "max"),
            anomaly_days=("anomaly_flag", "sum"),
        )
        .reset_index()
    )

    out.to_csv(args.output, index=False, encoding="utf-8")
    summary.to_csv(args.summary_output, index=False, encoding="utf-8")

    top_anomalies = out[out["anomaly_flag"]].copy()
    if not top_anomalies.empty:
        top_anomalies["abs_robust_z"] = top_anomalies["robust_z"].abs()
        top_anomalies = top_anomalies.sort_values(["abs_robust_z", "total_trip_cnt"], ascending=[False, False])

    lines = [
        "# Daily Date-Type OD Anomaly Report",
        "",
        f"- Input: `{args.input}`",
        f"- Output CSV: `{args.output}`",
        f"- Summary CSV: `{args.summary_output}`",
        f"- Date range: {out['date'].min()} - {out['date'].max()}",
        f"- Days: {len(out):,}",
        f"- Total trip_cnt: {out['total_trip_cnt'].sum():,.6f}",
        "",
        "## Date Type Summary",
        "",
        summary.to_markdown(index=False),
        "",
        "## Anomaly Days",
        "",
    ]
    if top_anomalies.empty:
        lines.append("- No anomaly days flagged by the current IQR/robust-z rule.")
    else:
        cols = [
            "ds",
            "date",
            "weekday_cn",
            "date_type_cn",
            "holiday_name",
            "total_trip_cnt",
            "robust_z",
            "pct_vs_category_median",
            "anomaly_direction",
            "anomaly_method",
        ]
        lines.append(top_anomalies[cols].to_markdown(index=False))
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)
    print(f"Wrote {args.summary_output}", flush=True)
    print(f"Wrote {args.report}", flush=True)


# Date dimension

def _parse_build_calendar_features_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build date_features.csv for model joins.")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--daily-anomaly", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def build_calendar_features(argv=None) -> None:
    args = _parse_build_calendar_features_args(argv)
    daily = args.daily_anomaly or args.base_dir / "qc" / "daily_date_type_od_anomaly.csv"
    output = args.output or args.base_dir / "outputs" / "date_features.csv"
    df = pd.read_csv(daily, dtype={"ds": "string"})
    df["date"] = pd.to_datetime(df["date"]).dt.date.astype(str)
    dt = pd.to_datetime(df["date"])
    df["month"] = dt.dt.month
    df["day"] = dt.dt.day
    df["day_of_week_numeric"] = dt.dt.weekday + 1
    df["day_of_week"] = df.get("weekday_cn", "")
    keep = [
        "date",
        "ds",
        "month",
        "day",
        "day_of_week",
        "day_of_week_numeric",
        "date_type",
        "date_type_cn",
        "is_weekend",
        "is_official_holiday",
        "is_spring_festival",
        "is_adjusted_workday",
        "holiday_name",
        "adjusted_workday_note",
        "anomaly_flag",
        "anomaly_direction",
        "anomaly_method",
        "robust_z",
        "pct_vs_category_median",
        "total_trip_cnt",
    ]
    out = df[[c for c in keep if c in df.columns]].drop_duplicates(subset=["date"]).sort_values("date")
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False, encoding="utf-8")
    print(f"Wrote {output}")
    print(f"Rows: {len(out):,}")
