"""Manufacture synthetic data outside the checkout and run the public workflow."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ.setdefault("USE_PYGEOS", "0")

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

REPO = Path(__file__).resolve().parents[1]
PARK_TYPES = ["社区公园", "游园", "综合公园", "专类公园", "生态公园", "自然（类）公园", "历史名园"]
PARK_LEVELS = ["一级", "二级", "三级", "四级", "市级", "国家级"]


def fixture(folder):
    folder.mkdir(parents=True)
    schema = pd.read_csv(REPO / "schema" / "data_dictionary.csv")
    rng = np.random.default_rng(718)
    origin_ids = [f"900000{i:02}" for i in range(1, 25)]
    park_ids = list(range(1001, 1008))
    dates = pd.date_range("2025-04-28", "2026-06-01")
    starts = [35.1 + i * 0.06 for i in range(6)]

    def emit(filename, rows):
        data = pd.DataFrame(rows)
        fields = schema[schema["file"].eq(filename)]["field"].tolist()
        for field in set(fields) - set(data.columns):
            data[field] = None
        data = data[fields]
        if filename.endswith(".parquet"):
            data.to_parquet(folder / filename, index=False)
        else:
            data.to_csv(folder / filename, index=False)

    units = []
    unit_boxes = []
    for i, uid in enumerate(origin_ids):
        lon, lat = 111.10 + (i % 6) * 0.067, starts[i // 6]
        pop = 240 + 27 * i
        units.append(dict(unit_id=uid, unit_name=f"Synthetic origin {i+1}", unit_district_code="900000",
                          unit_area_m2=3e6, unit_centroid_lon=lon, unit_centroid_lat=lat, unit_population=pop,
                          unit_population_age_0_14=40+3*i, unit_population_age_15_59=pop-95-4*i,
                          unit_population_age_60_64=30, unit_population_age_65_plus=25+i,
                          unit_poi_count=7+2*i, unit_bus_related_poi_count=2+i,
                          unit_metro_rail_related_poi_count=i//2,
                          unit_housing_price_anjuke2025_scale_yuan_m2=1000+19*i, unit_housing_price_rank=i/len(origin_ids)))
        unit_boxes.append(box(lon-0.024, lat-0.023, lon+0.024, lat+0.023))
    emit("residential_units.csv", units)
    gpd.GeoDataFrame({"unit_id": origin_ids}, geometry=unit_boxes, crs=4326).to_file(folder / "units.gpkg", driver="GPKG")
    pd.DataFrame({"unit_id": origin_ids, "unit_pop_density_persons_per_ha_mean": np.arange(len(units))+3}).to_csv(
        folder / "density.csv", index=False,
    )

    named = ["天坛公园", "颐和园", "圆明园遗址公园"]
    parks = []
    park_boxes = []
    for j, pid in enumerate(park_ids):
        lon = 111.12 + 0.061 * (j % 6)
        lat = 35.13 + 0.061 * (j % 3)
        parks.append(dict(park_id=pid, park_name=named[j] if j < 3 else f"Synthetic park {j+1}",
                          park_jurisdiction="市公园管理中心" if j < 4 else "Synthetic jurisdiction",
                          park_type=PARK_TYPES[j], park_level=PARK_LEVELS[j % 6], park_area_m2=45000+14000*j,
                          park_centroid_lon=lon, park_centroid_lat=lat, park_poi_count_inside=5+j,
                          park_poi_count_within_500m=12+3*j, park_bus_related_poi_count_within_500m=3+j,
                          park_metro_rail_related_poi_count_within_500m=j//2,
                          park_housing_price_mean_within_1250m_yuan_m2=900+j*65))
        park_boxes.append(box(lon-0.003, lat-0.003, lon+0.003, lat+0.003))
    emit("parks.csv", parks)
    gpd.GeoDataFrame({"序号": park_ids}, geometry=park_boxes, crs=4326).to_file(folder / "parks.gpkg", driver="GPKG")
    gpd.GeoDataFrame(geometry=[box(111.055, 35.06, 111.49, 35.33)], crs=4326).to_file(folder / "boundary.gpkg", driver="GPKG")

    dist = []
    facts = []
    for i, uid in enumerate(origin_ids):
        for j, pid in enumerate(park_ids):
            km = 0.34 + ((i * 6.3 + j * 9.8) % 68)
            dist.append(dict(unit_id=uid, park_id=pid, osm_route_distance_km=km,
                             centroid_to_centroid_distance_km=km/1.26,
                             origin_centroid_to_park_polygon_distance_km=km/1.26-0.03,
                             osm_routing_network="walk" if km/1.26 < 1.5 else "drive"))
            base = 5 + (60 + 3 * i + j * j) / (1 + km / 3)
            for k, day in enumerate(dates):
                flow = base * (1.0 + (k % 23) * 0.031) + rng.uniform(0, 5)
                facts.append(dict(unit_id=uid, park_id=pid, date=day.date(), daily_visit_flow=flow))
    emit("daily_unit_park_visits.parquet", facts)
    emit("unit_park_distances.parquet", dist)
    calendar = []
    wx = []
    for k, date in enumerate(dates):
        typ = "rest_day" if date.weekday() >= 5 else "regular_workday"
        if "2026-02-16" <= str(date.date()) <= "2026-02-23":
            typ = "spring_festival"
        elif k % 26 == 1:
            typ = "public_holiday"
        elif k % 37 == 0:
            typ = "adjusted_workday"
        calendar.append(dict(date=date.date(), iso_weekday=date.weekday()+1, calendar_day_type=typ, holiday_name=None))
        for j, pid in enumerate(park_ids):
            temp = (k % 48) - 12 + j * 0.2
            wx.append(dict(park_id=pid, date=date.date(), weather_code=[0,3,51,61,71][(k+j) % 5],
                           temperature_mean_c=temp, apparent_temperature_mean_c=temp-1,
                           precipitation_sum_mm=float(k % 13), snowfall_sum_cm=0.0, wind_speed_max_kmh=7.0,
                           shortwave_radiation_sum_mj_m2=10.0, relative_humidity_mean_pct=48.0, cloud_cover_mean_pct=50.0))
    emit("calendar.csv", calendar)
    emit("park_daily_weather.parquet", wx)
    events = [
        ("2025年五一", "2025-05-01", "2025-05-05"),
        ("2025年端午", "2025-05-31", "2025-06-02"),
        ("2025年国庆中秋连休", "2025-10-01", "2025-10-08"),
        ("2026年春节", "2026-02-15", "2026-02-23"),
        ("2026年五一", "2026-05-01", "2026-05-05"),
    ]
    official = []
    for k, (name, start, end) in enumerate(events):
        for j, (obj, scope, group) in enumerate([
            ("北京全市公园", "北京全市公园", "Citywide holidays"),
            ("北京市属公园", "北京市属公园", "Municipal holidays"),
            ("天坛公园", "单园", "天坛公园"), ("颐和园", "单园", "颐和园"), ("圆明园", "单园", "圆明园"),
        ]):
            if k == 1 and j >= 2 or k == 0 and j == 1 or k == 4 and j == 4:
                continue
            official.append({"时间段": name, "具体时间段": f"{start}—{end}", "统计口径": scope, "对象/公园": obj,
                             "数据": f"{(4 + k + j) * 3}万", "来源": "Synthetic smoke test",
                             "来源网址": "https://example.invalid/synthetic", "start_date": start, "end_date": end,
                             "selected_validation_group": group, "official_visits": (4+k+j)*30000, "od_visits": 5000+k*120+j})
    emit("official_visitation_validation.csv", official)


def run(root):
    data = root / "synthetic_records"
    fixture(data)
    output = root / "analysis_run"
    cfg = {
        "work_dir": str(output),
        "inputs": {"normalized_records": str(data), "unit_geometry": str(data / "units.gpkg"),
                   "park_geometry": str(data / "parks.gpkg"), "beijing_boundary": str(data / "boundary.gpkg"),
                   "unit_density_csv": str(data / "density.csv")},
        "processing": {"threads": 2, "memory_limit": "2GB"},
    }
    config = root / "smoke_config.json"
    config.write_text(json.dumps(cfg), encoding="utf-8")
    subprocess.run([sys.executable, str(REPO / "reproduce.py"), "records", "--config", str(config)], check=True)
    paper = output / "analysis" / "outputs" / "final_paper"
    status = pd.read_csv(output / "qc" / "figure_status.csv")
    expected = {
        "spatial_coverage_od_network",
        "dynamic_visitation_active_edges",
        "official_validation",
        "distance_decay_service_radius",
        "accessibility_realization",
        "pairflow_predictability",
    }
    assert set(status["figure"]) == expected and status["status"].eq("rendered").all()
    assert {p.name for p in (paper / "figures").iterdir()} == {name + ".png" for name in expected}
    assert not (output / "analysis" / "outputs" / "figures").exists()
    assert len(list((paper / "tables" / "manuscript").glob("table*.csv"))) == 5
    assert len(pd.read_csv(paper / "tables" / "fig08c_feature_mapping_audit.csv")) == 19
    assert len(pd.read_csv(paper / "tables" / "fig08_gain_by_seed_and_feature.csv")) == 5 * 19
    assert pd.read_csv(paper / "tables" / "gaussian_2sfca_computation_audit.csv")["catchment_km"].tolist() == [3, 5, 10]
    assert len(pd.read_csv(paper / "tables" / "fig03c_event_window_audit.csv")) == 28
    print("PASS: synthetic normalized records rebuilt and rendered six named PNGs, Table 1–5 and component audits.")
    print(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--keep-in", type=Path)
    args = p.parse_args()
    if args.keep_in:
        run(args.keep_in.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="beijing-park-od-smoke-") as folder:
            run(Path(folder))
