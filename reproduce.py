#!/usr/bin/env python3
"""Run the Beijing park OD archive from normalized records or authorized inputs."""
from __future__ import annotations

import argparse
from functools import partial
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


REPO = Path(__file__).resolve().parent
PUBLICATION_PLOTS = (
    "spatial_coverage_od_network",
    "dynamic_visitation_active_edges",
    "official_validation",
    "distance_decay_service_radius",
    "accessibility_realization",
    "pairflow_predictability",
)


def local_config(path):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    inputs = {k: (path.parent / Path(v).expanduser()).resolve()
              for k, v in cfg.get("inputs", {}).items() if v}
    work = (path.parent / Path(cfg["work_dir"]).expanduser()).resolve()
    if work == REPO or REPO in work.parents:
        raise ValueError("Set work_dir outside the code checkout, so results and caches cannot enter a commit.")
    settings = {"threads": 4, "memory_limit": "4GB", "minimum_park_radius_m": 50.0, **cfg.get("processing", {})}
    return work, inputs, settings


def run_stage(stage, *args, env=None):
    """Run one processing stage in its own process to release memory between stages."""
    print(f"Stage · {stage.rsplit('.', 1)[-1]}", flush=True)
    subprocess.run([sys.executable, str(REPO / "reproduce.py"), "_stage", stage, *map(str, args)],
                   check=True, cwd=REPO, env=env)


def _execute_stage(stage, argv):
    from importlib import import_module

    code = REPO / "code"
    category, module, function = stage.split(".")
    if category not in {"spatial", "attributes", "records"} or not (code / category / (module + ".py")).is_file():
        raise ValueError(f"Unknown processing stage: {stage}")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(code))
    getattr(import_module(f"{category}.{module}"), function)(argv)


def require_paths(inputs, keys):
    absent = [key for key in keys if not inputs.get(key) or not inputs[key].exists()]
    if absent:
        raise FileNotFoundError(f"Configure existing paths for: {', '.join(absent)}")


def restricted_build(work, inputs, settings):
    required = [
        "raw_od", "grid_coordinates", "raw_unit_boundary", "park_geometry", "poi_points",
        "housing_2025", "housing_2019", "population_rasters", "landcover_raster",
        "osm_walk_graph", "osm_drive_graph", "official_workbook",
    ]
    if not settings.get("fetch_weather", False):
        required.append("weather_cache")
    require_paths(inputs, required)
    if (work / "outputs" / "land_to_park_daily.csv").exists():
        raise FileExistsError("Restricted build outputs already exist. Choose a new work_dir for a full rerun.")
    for d in ["outputs", "qc", "logs", "external_data/unit_boundary", "outputs/weather"]:
        (work / d).mkdir(parents=True, exist_ok=True)
    os.environ.update({
        "PARK_OD_RAW_UNIT_BOUNDARY": str(inputs["raw_unit_boundary"]),
        "PARK_OD_HOUSING_2025": str(inputs["housing_2025"]),
        "PARK_OD_HOUSING_2019": str(inputs["housing_2019"]),
    })

    resources = ["--memory-limit", settings["memory_limit"], "--threads", settings["threads"]]
    grid = work / "outputs" / "destination_grid_candidates.csv"
    run_stage("spatial.allocation.prepare_grid_candidates", "--coordinates", inputs["grid_coordinates"], "--parks", inputs["park_geometry"], "--output", grid)
    run_stage("spatial.allocation.build_destination_weights", "--candidate-grid", grid, "--park-shp", inputs["park_geometry"])
    run_stage("records.aggregation.write_grid_flow_parts", "--od-file", inputs["raw_od"], "--chunksize", settings.get("od_chunk_size", 5000000))
    run_stage("records.aggregation.reduce_grid_flow_parts", *resources)
    run_stage("records.quality.audit_destination_mapping", "--od-file", inputs["raw_od"])
    run_stage("records.quality.audit_grid_flow_reduction", *resources)
    run_stage("attributes.calendar.summarize_daily_calendar", *resources)
    run_stage("attributes.origins.prepare_origin_sources")
    run_stage("spatial.allocation.build_origin_weights", "--grid-coordinates", inputs["grid_coordinates"])
    run_stage("records.aggregation.build_daily_facts", *resources)
    run_stage("attributes.calendar.build_calendar_features")
    run_stage("attributes.parks.prepare_park_inventory", "--park-shp", inputs["park_geometry"])
    attrs = ["--population-dir", inputs["population_rasters"], "--lulc-raster", inputs["landcover_raster"],
             "--poi-file", inputs["poi_points"]]
    run_stage("attributes.origins.build_origin_attributes", *attrs)
    run_stage("attributes.parks.build_park_features", *attrs, "--park-shp", inputs["park_geometry"])
    run_stage("spatial.routing.build_distances", "--park-shp", inputs["park_geometry"], "--walk-graphml", inputs["osm_walk_graph"],
          "--drive-graphml", inputs["osm_drive_graph"])
    local_cache = work / "outputs" / "weather" / "openmeteo_grid_cache"
    if inputs.get("weather_cache"):
        shutil.copytree(inputs["weather_cache"], local_cache, dirs_exist_ok=True)
    run_stage("attributes.weather.build_weather", *([] if settings.get("fetch_weather", False) else ["--cache-only"]))
    run_stage("records.aggregation.join_analysis_attributes", *resources)
    run_stage("records.quality.audit_model_outputs")
    run_stage("records.quality.audit_null_zero_semantics")
    subprocess.run([sys.executable, "-m", "analysis.analysis_tables"], check=True, cwd=REPO)


def render_publication_outputs(work, inputs, requested, records, density_available):
    import matplotlib.pyplot as plt
    import pandas as pd

    from analysis import accessibility, coverage, official_validation, pairflow_model, visit_patterns
    from analysis.paths import (
        BEIJING_BOUNDARY_SHAPE,
        MANUSCRIPT_TABLES,
        PARK_SHAPE,
        UNIT_GPKG,
        prepare_publication_directories,
    )
    from analysis.plotting import set_style

    prepare_publication_directories()
    set_style()

    official_path = records / "official_visitation_validation.csv" if records else inputs["official_workbook"]
    renderers = {
        "spatial_coverage_od_network": coverage.render_coverage_from_tables,
        "dynamic_visitation_active_edges": visit_patterns.render_event_patterns,
        "official_validation": partial(official_validation.build_official_comparison, official_path),
        "distance_decay_service_radius": visit_patterns.render_distance_patterns,
        "accessibility_realization": accessibility.build_accessibility_outputs,
        "pairflow_predictability": pairflow_model.build_model_outputs,
    }
    # The official match contributes a release record even when its plot is not requested.
    if records is None and "official_validation" not in requested:
        official_validation.build_official_comparison(official_path, render=False)

    geometries = (UNIT_GPKG, PARK_SHAPE, BEIJING_BOUNDARY_SHAPE)
    results = []
    for name in PUBLICATION_PLOTS:
        if name not in requested:
            continue
        if name in {"spatial_coverage_od_network", "accessibility_realization"} and not all(p.exists() for p in geometries):
            results.append((name, "not rendered", "Requires licensed unit/park geometries and a Beijing boundary."))
            continue
        if name == "pairflow_predictability" and not density_available:
            results.append((name, "not rendered", "Requires archived ASPECT zonal mean or density raster + unit geometry."))
            continue
        renderers[name]()
        results.append((name, "rendered", ""))
    pd.DataFrame(results, columns=["figure", "status", "reason"]).to_csv(work / "qc" / "figure_status.csv", index=False)
    plt.close("all")
    return MANUSCRIPT_TABLES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["records", "restricted"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--figures", nargs="*", choices=PUBLICATION_PLOTS, default=list(PUBLICATION_PLOTS),
                        help="Select figures by topic. Default: all six. Pass --figures alone for tables only.")
    args = parser.parse_args()
    work, inputs, settings = local_config(args.config.resolve())
    if args.mode == "records":
        require_paths(inputs, ["normalized_records"])
    work.mkdir(parents=True, exist_ok=True)
    (work / "qc").mkdir(exist_ok=True)
    os.environ.update({
        "PARK_OD_WORKDIR": str(work),
        "PARK_OD_MIN_PARK_RADIUS_M": str(settings["minimum_park_radius_m"]),
        "USE_PYGEOS": "0", "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(work / "mpl"),
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    sys.dont_write_bytecode = True
    for setting, env in {
        "park_geometry": "PARK_OD_PARK_GEOMETRY", "unit_geometry": "PARK_OD_UNIT_GEOMETRY",
        "beijing_boundary": "PARK_OD_CITY_BOUNDARY", "ring_roads": "PARK_OD_RING_ROADS",
    }.items():
        if setting in inputs and not (args.mode == "restricted" and setting == "unit_geometry"):
            os.environ[env] = str(inputs[setting])
    for env in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS"]:
        os.environ.setdefault(env, str(settings["threads"]))
    from analysis.analysis_tables import build_from_normalized_records
    from analysis.manuscript_tables import build_manuscript_tables

    if args.mode == "restricted":
        restricted_build(work, inputs, settings)
        final_tables = render_publication_outputs(work, inputs, args.figures, None, True)
        records = work / "outputs" / "release_v12"
        run_stage("records.release.build_normalized_release", "--base-dir", work, "--output-dir", records, "--write")
    else:
        records = inputs["normalized_records"]
        density = build_from_normalized_records(records, work, inputs, settings)
        final_tables = render_publication_outputs(work, inputs, args.figures, records, density)
    matched = final_tables / "final_fig05_official_validation_selected_records.csv"
    build_manuscript_tables(records, final_tables / "manuscript", matched=matched if matched.exists() and "official_validation" in args.figures else None)
    print(f"Done. Outputs: {work}; read qc/figure_status.csv for any skipped figures.")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "_stage":
        _execute_stage(sys.argv[2], sys.argv[3:])
    else:
        main()
