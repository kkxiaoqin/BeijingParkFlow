"""Build the five manuscript tables from the current release records."""

from __future__ import annotations

import shutil

import pandas as pd
import pyarrow.parquet as pq

from .paths import SCHEMA


RECORDS = [
    ("daily_unit_park_visits.parquet", "Date × origin unit × park", "date; unit_id; park_id", "Daily positive visitation flow"),
    ("residential_units.csv", "Origin unit", "unit_id", "Origin geometry summaries and attributes"),
    ("parks.csv", "Park", "park_id", "Park geometry summaries and attributes"),
    ("unit_park_distances.parquet", "Origin unit × park", "unit_id; park_id", "Straight-line, polygon and road-network distances"),
    ("calendar.csv", "Date", "date", "Calendar strata"),
    ("park_daily_weather.parquet", "Park × date", "park_id; date", "Daily weather"),
    ("official_visitation_validation.csv", "Object × holiday window × scope",
     "selected_validation_group; 对象/公园; start_date; end_date", "Official visitation comparison"),
]


GROUP_LABELS = {
    "Citywide holidays": "Citywide parks", "Municipal holidays": "Municipal parks",
    "圆明园": "Yuanmingyuan", "天坛公园": "Tiantan Park", "颐和园": "Summer Palace",
}


def build_manuscript_tables(records, output, matched=None):
    output.mkdir(parents=True, exist_ok=True)
    table1 = []
    for filename, grain, key, content in RECORDS:
        path = records / filename
        if path.suffix == ".parquet":
            meta = pq.ParquetFile(path).metadata
            size = (meta.num_rows, meta.num_columns)
        else:
            size = pd.read_csv(path).shape
        table1.append(("Table 1", filename, grain, key, *size, content))
    pd.DataFrame(table1, columns=["table_id", "file", "grain", "primary_key", "rows", "columns", "content"]).to_csv(
        output / "table01_data_records.csv", index=False,
    )
    for number, suffix in [(2, "core_entity_fields"), (3, "interaction_fields"), (4, "calendar_weather_fields")]:
        shutil.copyfile(SCHEMA / f"table{number:02}_fields.csv", output / f"table{number:02}_{suffix}.csv")

    official = pd.read_csv(matched or records / "official_visitation_validation.csv")
    groups = []
    for group, label in GROUP_LABELS.items():
        frame = official[official["selected_validation_group"].eq(group)]
        if frame.empty:
            continue
        obs, reference = frame["od_visits"], frame["official_visits"]
        ratio = obs / reference
        fitted = reference * ratio.median()
        groups.append(("Table 5", label, len(frame), ratio.median(), ratio.quantile(0.75) - ratio.quantile(0.25),
                       ((obs - fitted).abs() / fitted).median(), obs.rank().corr(reference.rank()), obs.corr(reference)))
    pd.DataFrame(groups, columns=[
        "table_id", "validation_group", "records", "median_od_to_official", "iqr_od_to_official",
        "median_abs_pct_error_after_group_calibration", "spearman_trend", "pearson_within_group_index",
    ]).to_csv(output / "table05_official_validation_summary.csv", index=False)
