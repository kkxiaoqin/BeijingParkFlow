"""Shared input and output locations for the analysis layer."""

from __future__ import annotations

import os
from pathlib import Path


CHECKOUT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("PARK_OD_WORKDIR", CHECKOUT / "run")).resolve()
SCHEMA = CHECKOUT / "schema"
OUTPUTS = ROOT / "outputs"

ANALYSIS_OUTPUTS = ROOT / "analysis" / "outputs"
TABLES = ANALYSIS_OUTPUTS / "tables"
SUPPORT_TABLES = TABLES / "scientificdata"
MANUSCRIPT_PLOTS = ANALYSIS_OUTPUTS / "final_paper" / "figures"
MANUSCRIPT_TABLES = ANALYSIS_OUTPUTS / "final_paper" / "tables"

WIDE_PARQUET = OUTPUTS / "model_unit_to_park_daily_features.parquet"
FACT_PARQUET = OUTPUTS / "model_fact_unit_to_park_daily.parquet"
DISTANCE_PARQUET = OUTPUTS / "unit_park_od_distance.parquet"
UNIT_FEATURES_CSV = OUTPUTS / "unit_model_features.csv"
PARK_FEATURES_CSV = OUTPUTS / "park_model_features.csv"
MIN_PARK_EQUIVALENT_RADIUS_M = float(os.environ.get("PARK_OD_MIN_PARK_RADIUS_M", "50"))

UNIT_GPKG = Path(os.environ.get(
    "PARK_OD_UNIT_GEOMETRY", ROOT / "external_data" / "unit_boundary" / "beijing_village_units_wgs84.gpkg"
))
PARK_SHAPE = Path(os.environ.get("PARK_OD_PARK_GEOMETRY", ROOT / "inputs" / "park_boundaries.shp"))
RING_SHAPE = Path(os.environ.get("PARK_OD_RING_ROADS", ROOT / "inputs" / "ring_roads.gpkg"))
BEIJING_BOUNDARY_SHAPE = Path(os.environ.get("PARK_OD_CITY_BOUNDARY", ROOT / "inputs" / "beijing_boundary.gpkg"))


def prepare_publication_directories() -> None:
    for path in (SUPPORT_TABLES, MANUSCRIPT_PLOTS, MANUSCRIPT_TABLES):
        path.mkdir(parents=True, exist_ok=True)
