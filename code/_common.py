#!/usr/bin/env python3
"""Shared helpers for the 2025 park OD model pipeline."""

from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("USE_PYGEOS", "0")

import numpy as np
import pandas as pd
import rasterio
from pyproj import Geod


BASE_DIR = Path(os.environ.get("PARK_OD_WORKDIR", Path(__file__).resolve().parents[1] / "run")).resolve()
METRIC_EPSG = 32650
GRID_SIZE_M = 100.0


LULC_CLASSES = {
    1: "water",
    2: "trees",
    4: "flooded_vegetation",
    5: "crops",
    7: "built_area",
    8: "bare_ground",
    9: "snow_ice",
    10: "clouds",
    11: "rangeland",
}


BROAD_POI_PATTERNS = {
    "catering": ["餐饮"],
    "shopping": ["购物"],
    "residential": ["商务住宅", "住宅", "小区"],
    "work": ["公司企业", "商务", "产业园", "写字楼"],
    "education": ["科教", "学校", "教育"],
    "medical": ["医疗", "医院", "诊所", "药房"],
    "sports": ["体育", "休闲"],
    "scenic": ["风景", "名胜", "公园"],
    "transport": ["交通", "公交", "地铁", "轨道"],
    "life_service": ["生活服务"],
}


def clean_string_series(s: pd.Series) -> pd.Series:
    return s.astype("string").str.replace(r"\s+", " ", regex=True).str.strip()


def classify_poi_category(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    for broad, patterns in BROAD_POI_PATTERNS.items():
        if any(p in text for p in patterns):
            return broad
    return "other"


def poi_mix_entropy(counts: pd.Series) -> float:
    counts = counts[counts > 0].astype(float)
    if counts.empty:
        return 0.0
    probs = counts / counts.sum()
    k = len(probs)
    if k <= 1:
        return 0.0
    return float(-(probs * np.log(probs)).sum() / math.log(k))


def weighted_average_sql(value_col: str, weight_col: str, valid_expr: str | None = None) -> str:
    if valid_expr is None:
        valid_expr = f"{value_col} IS NOT NULL"
    return (
        "CASE "
        f"WHEN SUM(CASE WHEN {valid_expr} THEN {weight_col} ELSE 0 END) > 0 "
        f"THEN SUM(CASE WHEN {valid_expr} THEN {value_col} * {weight_col} ELSE 0 END) "
        f"/ SUM(CASE WHEN {valid_expr} THEN {weight_col} ELSE 0 END) "
        "ELSE NULL END"
    )


def pixel_area_hectares_for_window(src: rasterio.io.DatasetReader, window: rasterio.windows.Window) -> np.ndarray:
    transform = src.window_transform(window)
    geod = Geod(ellps="WGS84")
    height = int(window.height)
    left = transform.c
    right = transform.c + transform.a
    areas = np.empty(height, dtype="float32")
    for row in range(height):
        top = transform.f + transform.e * row
        bottom = transform.f + transform.e * (row + 1)
        area_m2, _ = geod.polygon_area_perimeter(
            [left, right, right, left],
            [top, top, bottom, bottom],
        )
        areas[row] = abs(area_m2) / 10000.0
    return areas


def pixel_area_m2_at_latitude(src: rasterio.io.DatasetReader, latitude: float) -> float:
    """Approximate one raster pixel area in square meters at a latitude."""
    transform = src.transform
    if src.crs and src.crs.is_projected:
        return abs(transform.a * transform.e)
    left = transform.c
    right = transform.c + transform.a
    top = latitude + abs(transform.e) / 2.0
    bottom = latitude - abs(transform.e) / 2.0
    geod = Geod(ellps="WGS84")
    area_m2, _ = geod.polygon_area_perimeter(
        [left, right, right, left],
        [top, top, bottom, bottom],
    )
    return abs(float(area_m2))


def density_to_count_raster(density_raster: Path, count_raster: Path, rebuild: bool = False) -> Path:
    """Convert ASPECT persons/ha density to people-count pixels."""
    if count_raster.exists() and not rebuild:
        return count_raster

    count_raster.parent.mkdir(parents=True, exist_ok=True)
    output_nodata = -9999.0
    with rasterio.open(density_raster) as src:
        profile = src.profile.copy()
        profile.update(
            dtype="float32",
            nodata=output_nodata,
            compress="deflate",
            predictor=2,
            tiled=True,
            blockxsize=256,
            blockysize=256,
        )
        with rasterio.open(count_raster, "w", **profile) as dst:
            for _, window in src.block_windows(1):
                density = src.read(1, window=window).astype("float32", copy=False)
                areas_ha = pixel_area_hectares_for_window(src, window)
                valid = np.isfinite(density) & (density >= 0)
                if src.nodata is not None and np.isfinite(src.nodata):
                    valid &= density != src.nodata

                area_grid = np.broadcast_to(areas_ha[:, None], density.shape)
                count = np.full(density.shape, output_nodata, dtype="float32")
                count[valid] = density[valid] * area_grid[valid]
                dst.write(count, 1, window=window)
    return count_raster
