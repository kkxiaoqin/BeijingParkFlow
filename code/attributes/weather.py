"""Build the daily park weather table from Open-Meteo responses."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from _common import BASE_DIR


BASE_URL = "https://archive-api.open-meteo.com/v1/archive"
DEFAULT_DAILY_VARS = [
    "weather_code",
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "apparent_temperature_mean",
    "apparent_temperature_max",
    "apparent_temperature_min",
    "precipitation_sum",
    "rain_sum",
    "snowfall_sum",
    "precipitation_hours",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
    "daylight_duration",
    "sunshine_duration",
    "relative_humidity_2m_mean",
    "pressure_msl_mean",
    "cloud_cover_mean",
]


def _parse_build_weather_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build outputs/weather/park_weather_daily.csv.")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--park-features", type=Path, default=None)
    parser.add_argument("--date-features", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--qc-output", type=Path, default=None)
    parser.add_argument("--grid-size", type=float, default=0.1)
    parser.add_argument("--request-interval", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--cache-only", action="store_true", help="Require local archived weather responses; do not call the API.")
    parser.add_argument("--fill-missing-with-nearest-cache", action="store_true")
    parser.add_argument("--daily-vars", default=",".join(DEFAULT_DAILY_VARS))
    return parser.parse_args(argv)


def _resolve_build_weather_paths(args: argparse.Namespace) -> argparse.Namespace:
    outputs = args.base_dir / "outputs"
    args.park_features = args.park_features or outputs / "park_model_features.csv"
    args.date_features = args.date_features or outputs / "date_features.csv"
    args.output = args.output or outputs / "weather" / "park_weather_daily.csv"
    args.cache_dir = args.cache_dir or outputs / "weather" / "openmeteo_grid_cache"
    args.qc_output = args.qc_output or args.base_dir / "qc" / "park_weather_daily_qc.csv"
    return args


def snap_coordinate(value: float, grid_size: float) -> float:
    return round(round(value / grid_size) * grid_size, 6)


def grid_id(lon: float, lat: float) -> str:
    return f"{lon:.3f}_{lat:.3f}"


def load_parks(args: argparse.Namespace) -> pd.DataFrame:
    parks = pd.read_csv(
        args.park_features,
        usecols=["park_seq", "park_centroid_lon_calc", "park_centroid_lat_calc"],
    )
    parks = parks.dropna(subset=["park_seq", "park_centroid_lon_calc", "park_centroid_lat_calc"]).copy()
    parks["park_seq"] = parks["park_seq"].astype(float).astype("int64")
    parks["weather_grid_lon"] = parks["park_centroid_lon_calc"].map(lambda x: snap_coordinate(float(x), args.grid_size))
    parks["weather_grid_lat"] = parks["park_centroid_lat_calc"].map(lambda x: snap_coordinate(float(x), args.grid_size))
    parks["weather_grid_id"] = [grid_id(lon, lat) for lon, lat in zip(parks["weather_grid_lon"], parks["weather_grid_lat"])]
    return parks


def load_dates(args: argparse.Namespace) -> tuple[str, str, set[str]]:
    dates = pd.read_csv(args.date_features, usecols=["date"])
    parsed = pd.to_datetime(dates["date"], errors="raise").dt.strftime("%Y-%m-%d")
    return parsed.min(), parsed.max(), set(parsed)


def cache_path_for(args: argparse.Namespace, lon: float, lat: float) -> Path:
    return args.cache_dir / f"{grid_id(lon, lat)}.json"


def request_weather(args: argparse.Namespace, lon: float, lat: float, start_date: str, end_date: str) -> dict[str, Any]:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": args.daily_vars,
        "timezone": "Asia/Shanghai",
        "cell_selection": "land",
    }
    last_error: Exception | None = None
    for attempt in range(1, args.max_retries + 1):
        try:
            response = requests.get(BASE_URL, params=params, timeout=args.timeout)
            if response.status_code >= 400:
                body = response.text[:500].replace("\n", " ")
                raise RuntimeError(f"HTTP {response.status_code}: {body}")
            payload = response.json()
            if "daily" not in payload or "time" not in payload["daily"]:
                raise ValueError(f"Open-Meteo response missing daily data: {payload}")
            return payload
        except Exception as exc:  # noqa: BLE001 - preserve the API error detail for retries.
            last_error = exc
            if attempt < args.max_retries:
                time.sleep(args.request_interval * attempt)
    raise RuntimeError(f"Weather request failed for lon={lon}, lat={lat}: {last_error}") from last_error


def request_weather_batch(
    args: argparse.Namespace,
    grids: list[dict[str, Any]],
    start_date: str,
    end_date: str,
) -> list[dict[str, Any]]:
    if len(grids) == 1:
        grid = grids[0]
        return [
            request_weather(
                args,
                float(grid["weather_grid_lon"]),
                float(grid["weather_grid_lat"]),
                start_date,
                end_date,
            )
        ]

    params = {
        "latitude": ",".join(f"{float(grid['weather_grid_lat']):.6f}" for grid in grids),
        "longitude": ",".join(f"{float(grid['weather_grid_lon']):.6f}" for grid in grids),
        "start_date": start_date,
        "end_date": end_date,
        "daily": args.daily_vars,
        "timezone": "Asia/Shanghai",
        "cell_selection": "land",
    }
    last_error: Exception | None = None
    for attempt in range(1, args.max_retries + 1):
        try:
            response = requests.get(BASE_URL, params=params, timeout=args.timeout)
            if response.status_code >= 400:
                body = response.text[:500].replace("\n", " ")
                raise RuntimeError(f"HTTP {response.status_code}: {body}")
            payload = response.json()
            payloads = payload if isinstance(payload, list) else [payload]
            if len(payloads) != len(grids):
                raise ValueError(f"Expected {len(grids)} location payloads, got {len(payloads)}")
            for item in payloads:
                if "daily" not in item or "time" not in item["daily"]:
                    raise ValueError(f"Open-Meteo response missing daily data: {item}")
            return payloads
        except Exception as exc:  # noqa: BLE001 - preserve the API error detail for retries.
            last_error = exc
            if attempt < args.max_retries:
                time.sleep(args.request_interval * attempt)
    raise RuntimeError(f"Weather batch request failed for {len(grids)} grids: {last_error}") from last_error


def chunk_records(records: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    size = max(1, size)
    return [records[i : i + size] for i in range(0, len(records), size)]


def daily_payload_to_frame(payload: dict[str, Any], lon: float, lat: float) -> pd.DataFrame:
    daily = payload["daily"]
    rows = pd.DataFrame({"date": daily["time"]})
    for key, values in daily.items():
        if key == "time":
            continue
        rows[f"weather_{key}"] = values
    rows["weather_grid_lon"] = lon
    rows["weather_grid_lat"] = lat
    rows["weather_grid_id"] = grid_id(lon, lat)
    rows["weather_source_grid_lon"] = lon
    rows["weather_source_grid_lat"] = lat
    rows["weather_source_grid_id"] = grid_id(lon, lat)
    rows["weather_imputed_from_nearest_grid"] = 0
    rows["weather_impute_distance_deg"] = 0.0
    return rows


def append_nearest_cached_weather(
    grid_frames: list[pd.DataFrame],
    failed_grids: list[dict[str, Any]],
) -> list[pd.DataFrame]:
    if not failed_grids:
        return grid_frames
    if not grid_frames:
        raise RuntimeError("Cannot fill failed weather grids because no successful cache frames exist.")

    successful = pd.concat(
        [
            frame[["weather_grid_id", "weather_grid_lon", "weather_grid_lat"]].head(1)
            for frame in grid_frames
        ],
        ignore_index=True,
    )
    filled_frames = list(grid_frames)
    frame_by_grid = {frame["weather_grid_id"].iloc[0]: frame for frame in grid_frames}

    for failed in failed_grids:
        target_lon = float(failed["weather_grid_lon"])
        target_lat = float(failed["weather_grid_lat"])
        distances = (
            (successful["weather_grid_lon"] - target_lon) ** 2
            + (successful["weather_grid_lat"] - target_lat) ** 2
        ) ** 0.5
        nearest_idx = int(distances.idxmin())
        nearest = successful.loc[nearest_idx]
        source_id = nearest["weather_grid_id"]
        fill = frame_by_grid[source_id].copy()
        fill["weather_grid_lon"] = target_lon
        fill["weather_grid_lat"] = target_lat
        fill["weather_grid_id"] = failed["weather_grid_id"]
        fill["weather_source_grid_lon"] = float(nearest["weather_grid_lon"])
        fill["weather_source_grid_lat"] = float(nearest["weather_grid_lat"])
        fill["weather_source_grid_id"] = source_id
        fill["weather_imputed_from_nearest_grid"] = 1
        fill["weather_impute_distance_deg"] = float(math.sqrt((float(nearest["weather_grid_lon"]) - target_lon) ** 2 + (float(nearest["weather_grid_lat"]) - target_lat) ** 2))
        filled_frames.append(fill)
    return filled_frames


def build_weather(argv=None) -> None:
    args = _resolve_build_weather_paths(_parse_build_weather_args(argv))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.qc_output.parent.mkdir(parents=True, exist_ok=True)

    parks = load_parks(args)
    start_date, end_date, expected_dates = load_dates(args)
    grids = (
        parks[["weather_grid_id", "weather_grid_lon", "weather_grid_lat"]]
        .drop_duplicates()
        .sort_values("weather_grid_id")
        .reset_index(drop=True)
    )
    print(
        f"Fetching weather for {len(grids):,} snapped grids, "
        f"{len(parks):,} parks, {start_date} to {end_date}.",
        flush=True,
    )

    grid_frames = []
    failed_grids = []
    grids_to_fetch = []
    for i, row in grids.iterrows():
        lon = float(row["weather_grid_lon"])
        lat = float(row["weather_grid_lat"])
        gid = row["weather_grid_id"]
        cache_path = cache_path_for(args, lon, lat)
        if cache_path.exists() and not args.overwrite_cache:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            frame = daily_payload_to_frame(payload, lon, lat)
            grid_frames.append(frame)
        else:
            grids_to_fetch.append(
                {
                    "weather_grid_id": gid,
                    "weather_grid_lon": lon,
                    "weather_grid_lat": lat,
                    "grid_number": i + 1,
                }
            )

    print(
        f"Loaded {len(grid_frames):,} weather grids from cache; "
        f"{len(grids_to_fetch):,} grids need API fetch.",
        flush=True,
    )

    if args.cache_only and grids_to_fetch:
        raise FileNotFoundError(f"{len(grids_to_fetch)} required weather response(s) are absent from {args.cache_dir}")
    for batch_i, batch in enumerate(chunk_records(grids_to_fetch, args.batch_size), start=1):
        ids = ", ".join(str(row["weather_grid_id"]) for row in batch)
        print(f"API batch {batch_i:,}: {ids}", flush=True)
        try:
            payloads = request_weather_batch(args, batch, start_date, end_date)
            for row, payload in zip(batch, payloads):
                lon = float(row["weather_grid_lon"])
                lat = float(row["weather_grid_lat"])
                cache_path = cache_path_for(args, lon, lat)
                cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                frame = daily_payload_to_frame(payload, lon, lat)
                grid_frames.append(frame)
            if args.request_interval:
                time.sleep(args.request_interval)
        except Exception as exc:  # noqa: BLE001 - record failed grids in QC.
            print(f"Failed API batch {batch_i:,}: {exc}", flush=True)
            for row in batch:
                failed_grids.append(
                    {
                        "weather_grid_id": row["weather_grid_id"],
                        "weather_grid_lon": float(row["weather_grid_lon"]),
                        "weather_grid_lat": float(row["weather_grid_lat"]),
                        "error": str(exc),
                    }
                )

    if failed_grids:
        failed_path = args.output.parent / "park_weather_failed_grids.csv"
        pd.DataFrame(failed_grids).to_csv(failed_path, index=False, encoding="utf-8")
        if not args.fill_missing_with_nearest_cache:
            raise RuntimeError(f"{len(failed_grids)} weather grids failed. See {failed_path}.")
        print(f"Filling {len(failed_grids):,} failed grids from nearest successful cached grid.", flush=True)
        grid_frames = append_nearest_cached_weather(grid_frames, failed_grids)

    grid_weather = pd.concat(grid_frames, ignore_index=True)
    missing_dates = sorted(expected_dates - set(grid_weather["date"]))
    if missing_dates:
        raise RuntimeError(f"Weather API did not return all expected dates. Missing examples: {missing_dates[:5]}")

    park_weather = parks[
        ["park_seq", "weather_grid_id", "weather_grid_lon", "weather_grid_lat"]
    ].merge(grid_weather, on=["weather_grid_id", "weather_grid_lon", "weather_grid_lat"], how="left")
    park_weather = park_weather.sort_values(["date", "park_seq"]).reset_index(drop=True)
    park_weather.to_csv(args.output, index=False, encoding="utf-8")

    qc = pd.DataFrame(
        [
            {
                "output": str(args.output),
                "parks": int(parks["park_seq"].nunique()),
                "weather_grids": int(len(grids)),
                "dates": int(park_weather["date"].nunique()),
                "rows": int(len(park_weather)),
                "expected_rows": int(parks["park_seq"].nunique() * len(expected_dates)),
                "missing_weather_code_rows": int(park_weather["weather_weather_code"].isna().sum())
                if "weather_weather_code" in park_weather.columns
                else None,
                "failed_grid_count": int(len(failed_grids)),
                "imputed_grid_count": int(len(failed_grids)) if args.fill_missing_with_nearest_cache else 0,
                "imputed_park_day_rows": int(park_weather["weather_imputed_from_nearest_grid"].sum())
                if "weather_imputed_from_nearest_grid" in park_weather.columns
                else 0,
                "date_min": park_weather["date"].min(),
                "date_max": park_weather["date"].max(),
                "daily_variables": args.daily_vars,
                "source": BASE_URL,
            }
        ]
    )
    qc.to_csv(args.qc_output, index=False, encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)
    print(f"Wrote {args.qc_output}", flush=True)
