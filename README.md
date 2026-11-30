# Beijing park visitation

Processing and reproduction code for the 400-day Beijing residential unit-to-park visitation dataset, covering 28 April 2025 through 1 June 2026.

## Run

Use Python 3.8.19 and the versions in [requirements.lock.txt](requirements.lock.txt).

```bash
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
cp configs/example.json ../beijing-park-od.local.json
```

Fill in the input paths and set `work_dir` outside the checkout. Relative paths start from the directory containing the configuration file.

| Mode | Command |
| --- | --- |
| Reproduce from the seven normalized records | `python reproduce.py records --config ../beijing-park-od.local.json` |
| Build records from authorized source inputs and reproduce the analyses | `python reproduce.py restricted --config ../beijing-park-od.local.json` |

The default run generates all six PNGs when their inputs are available. Select figures by topic with `--figures official_validation distance_decay_service_radius`. Pass `--figures` by itself for tables only.

## Inputs

### Normalized records

Point `normalized_records` to a directory containing the seven files below. The [field dictionary](schema/data_dictionary.csv) describes their types and units.

| File | Row key |
| --- | --- |
| `daily_unit_park_visits.parquet` | `date`, `unit_id`, `park_id`, with positive allocated flow |
| `residential_units.csv` | `unit_id` |
| `parks.csv` | `park_id` |
| `unit_park_distances.parquet` | `unit_id`, `park_id` |
| `calendar.csv` | `date` |
| `park_daily_weather.parquet` | `park_id`, `date` |
| `official_visitation_validation.csv` | Validation group, object, start date and end date |

- For the coverage and accessibility maps, set `unit_geometry` with `unit_id`, `park_geometry` with `park_id` or `序号`, and `beijing_boundary`. Set `ring_roads` to include the ring-road layer.
- For the pair-flow model, set `unit_density_csv` with `unit_id` and `unit_pop_density_persons_per_ha_mean`. Alternatively, set `population_density_raster` and `unit_geometry` to calculate the ASPECT zonal mean.

### Authorized source inputs

Obtain the source files from their providers and use the authorized snapshots. The historical raw OD CSV is approximately 104 GB. Allow additional disk space for chunk files and analysis tables.

| Config key | Input |
| --- | --- |
| `raw_od` | CSV with `o_geoid_100`, `d_geoid_100`, `ds` (YYYYMMDD), `trip_cnt`, `avg_duration`, `avg_distance` |
| `grid_coordinates` | GCJ-02 grid centres with `d_geoid_100`, `lon`, `lat` |
| `raw_unit_boundary` | Polygons with a declared CRS and fields `XZQDM`, `XZQMC`, `BSM`, `SHAPE_Leng`, `SHAPE_Area`, `面` |
| `park_geometry` | Original park polygons with `序号`, `公园名`, `所属区_`, `类型`, `级别`, `地址` |
| `poi_points` | WGS84 CSV with `longitude`, `latitude`, `std_tag`, `di_tag`, `ext_tag` |
| `housing_2025` | GB18030 CSV with `longitude_wgs84`, `latitude_wgs84`, `average` |
| `housing_2019` | UTF-8 CSV with `wgs84lng`, `wgs84lat`, `小区`, `单价（元/平米）`, `总价（万元）`, `面积`, `成交时间`, `户型` |
| `population_rasters` | ASPECT density rasters in persons per hectare, with the all-age layer and four age groups listed in [origins.py](code/attributes/origins.py) |
| `landcover_raster` | Original Esri/Impact Observatory land-cover raster with source class codes and CRS |
| `osm_walk_graph`, `osm_drive_graph` | Archived OSM GraphML snapshots |
| `weather_cache` | Archived Open-Meteo JSON responses for the 0.1° request grid and study dates. Set `fetch_weather` to `true` to fetch missing responses into the working directory. |
| `official_workbook` | Excel workbook with `时间段`, `具体时间段`, `统计口径`, `对象/公园`, `数据`, `来源`, `来源网址` |

## Figures and audit tables

Paths are relative to `work_dir`. Find PNGs in `analysis/outputs/final_paper/figures/`, figure audits in `analysis/outputs/final_paper/tables/`, manuscript Tables 1–5 in the `manuscript/` subdirectory, and quality checks and figure status in `qc/`.

| PNG | Companion audit |
| --- | --- |
| `spatial_coverage_od_network.png` | Park-type case and inset membership tables in `analysis/outputs/tables/scientificdata/` |
| `dynamic_visitation_active_edges.png` | `fig03c_event_window_audit.csv` gives the event windows, observed days and ratios to each park type's full-study median. |
| `official_validation.png` | `final_fig05_official_validation_selected_records.csv` gives the matched scopes and dates. Table 5 summarizes the ratios, calibrated error and correlations. |
| `distance_decay_service_radius.png` | `final_fig06_osm_euclidean_distance_share_comparison.csv` and the service-radius tables give distance-bin shares and flow-weighted P80. |
| `accessibility_realization.png` | `gaussian_2sfca_computation_audit.csv` and the accessibility tables cover the three catchments, park-level P95, overlap exclusions, mismatch classes and threshold sensitivity. |
| `pairflow_predictability.png` | `fig08c_feature_mapping_audit.csv` maps the 19 variables. `fig08_gain_by_seed_and_feature.csv` and the group-gain table give the gain breakdown. |

[Example settings](configs/example.json) include the 50 m minimum equivalent park radius. [The model module](analysis/pairflow_model.py) specifies the features, seeds, sampling and training settings.

## Code and checks

- `code/` builds and checks the normalized records from source inputs.
- `analysis/` rebuilds analysis tables and generates figures, audits and manuscript tables.
- `schema/` defines the release fields and crosswalk.

```bash
python tests/spatial_smoke.py
python tests/smoke.py
```

The tests use synthetic data to check flow conservation through both spatial allocations and reproduce the six figures, Tables 1–5 and their audits.
