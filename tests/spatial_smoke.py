"""Check raw OD allocations, daily facts, calendar and quality reports on invented data."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("USE_PYGEOS", "0")

from coord_convert.transform import wgs2gcj
import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import box

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from reproduce import run_stage


def run(work):
    work.mkdir(parents=True, exist_ok=True)
    for directory in ("outputs", "qc"):
        (work / directory).mkdir(exist_ok=True)
    env = {**os.environ, "USE_PYGEOS": "0", "PARK_OD_WORKDIR": str(work),
           "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"}
    xy = Transformer.from_crs(4326, 32650, always_xy=True)
    ox, oy = xy.transform(116.00, 39.11)
    dx, dy = xy.transform(116.07, 39.11)

    def geometry(name, metadata, shapes):
        gdf = gpd.GeoDataFrame(metadata, geometry=shapes, crs=32650).to_crs(4326)
        path = work / name
        gdf.to_file(path, driver="GPKG")
        return path

    parks = geometry("synthetic_parks.gpkg", {"序号": [101, 102], "公园名": ["Park X", "Park Y"], "所属区_": ["Synthetic", "Synthetic"]},
                     [box(dx-100, dy-100, dx+15, dy+100), box(dx-15, dy-100, dx+100, dy+100)])
    units = geometry("synthetic_units.gpkg", {"unit_id": ["001", "002"], "unit_name": ["Unit X", "Unit Y"], "district_code": ["0", "0"]},
                     [box(ox-100, oy-100, ox+10, oy+100), box(ox-10, oy-100, ox+100, oy+100)])
    coords = work / "synthetic_coordinates.csv"
    records = [[str(k), *wgs2gcj(lon, 39.11)] for k, lon in [(11, 116.00), (23, 116.07)]]
    pd.DataFrame(records, columns=["d_geoid_100", "lon", "lat"]).to_csv(coords, index=False)
    raw = work / "synthetic_od.csv"
    pd.DataFrame(
        [[11, 23, "20250428", 100, 5, 10], [11, 23, "20250429", 60, 5, 10], [11, 23, "20250501", 0, 5, 10]],
        columns=["o_geoid_100", "d_geoid_100", "ds", "trip_cnt", "avg_duration", "avg_distance"],
    ).to_csv(raw, index=False)

    candidates = work / "outputs" / "candidate_grids.csv"
    run_stage("spatial.allocation.prepare_grid_candidates", "--coordinates", coords, "--parks", parks, "--output", candidates, env=env)
    run_stage("spatial.allocation.build_destination_weights", "--candidate-grid", candidates, "--park-shp", parks, env=env)
    run_stage("records.aggregation.write_grid_flow_parts", "--od-file", raw, env=env)
    resources = ("--threads", 2, "--memory-limit", "1GB")
    run_stage("records.aggregation.reduce_grid_flow_parts", *resources, env=env)
    run_stage("records.quality.audit_destination_mapping", "--od-file", raw, env=env)
    run_stage("records.quality.audit_grid_flow_reduction", *resources, env=env)
    run_stage("attributes.calendar.summarize_daily_calendar", *resources, env=env)
    run_stage("spatial.allocation.build_origin_weights", "--grid-coordinates", coords, "--unit-boundary", units, env=env)
    run_stage("records.aggregation.build_daily_facts", *resources, env=env)
    run_stage("attributes.calendar.build_calendar_features", env=env)
    dest = pd.read_csv(work / "outputs" / "grid_park_mapping_100m.csv")
    origin = pd.read_csv(work / "outputs" / "grid_to_unit_100m.csv")
    np.testing.assert_allclose(dest.groupby("d_geoid_100")["weight"].sum(), 1.0)
    weight = next(c for c in ("weight", "unit_weight", "area_weight", "allocation_weight") if c in origin)
    np.testing.assert_allclose(origin.groupby("o_geoid_100")[weight].sum(), 1.0)
    fact = pd.read_parquet(work / "outputs" / "model_fact_unit_to_park_daily.parquet")
    np.testing.assert_allclose(fact.groupby("date")["daily_flow_count"].sum().to_numpy(), [100, 60, 0])
    assert len(fact) == 12 and not fact.duplicated(["date", "unit_id", "park_seq"]).any()
    calendar = pd.read_csv(work / "outputs" / "date_features.csv").set_index("date")
    assert calendar.loc["2025-04-28", "date_type"] == "workday"
    assert calendar.loc["2025-05-01", "date_type"] == "holiday"
    assert calendar.loc["2025-05-01", "total_trip_cnt"] == 0
    assert pd.isna(calendar.loc["2025-05-01", "pct_vs_category_median"])
    assert (work / "qc" / "qc_report.md").is_file()
    report = (work / "qc" / "final_output_validation.md").read_text(encoding="utf-8")
    assert "Final minus part trip total: 0.000000000" in report
    assert "Sample key mismatches against parts: 0" in report
    print("PASS: both synthetic allocations conserved flow. Daily facts, calendar and quality reports checked.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="beijing-park-od-spatial-") as directory:
        run(Path(directory))
