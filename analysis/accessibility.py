"""Estimate Gaussian catchment access and audit realized visitation and mismatches."""

from __future__ import annotations

import math

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .paths import (
    BEIJING_BOUNDARY_SHAPE,
    DISTANCE_PARQUET,
    MANUSCRIPT_TABLES,
    PARK_SHAPE,
    RING_SHAPE,
    TABLES,
    UNIT_GPKG,
)
from .plotting import COLORS, TOKENS, clean_axis, save_manuscript_plot


PARK_DOMINATED_ORIGIN_SHARE = 0.90


def read_filtered_distance(unit: pd.DataFrame, park: pd.DataFrame) -> pd.DataFrame:
    valid_units = set(unit["unit_id"].astype(str))
    valid_parks = set(park["park_seq"].astype("int64"))
    cols = [
        "unit_id",
        "park_seq",
        "osm_network_distance_km",
        "euclidean_centroid_distance_km",
        "osm_network_type",
        "osm_route_fallback",
    ]
    dist = pd.read_parquet(DISTANCE_PARQUET, columns=cols)
    dist["unit_id"] = dist["unit_id"].astype(str)
    dist["park_seq"] = dist["park_seq"].astype("int64")
    dist = dist[dist["unit_id"].isin(valid_units) & dist["park_seq"].isin(valid_parks)].copy()
    dist["analysis_distance_km"] = dist["osm_network_distance_km"].replace([np.inf, -np.inf], np.nan)
    dist["analysis_distance_km"] = dist["analysis_distance_km"].fillna(dist["euclidean_centroid_distance_km"])
    return dist


def compute_gaussian_2sfca(unit: pd.DataFrame, park: pd.DataFrame, cutoffs: tuple[float, ...] = (3.0, 5.0, 10.0)) -> pd.DataFrame:
    unit_core = unit[["unit_id", "unit_total_flow", "visited_parks", "unit_pop_total", "house_price_2025_equivalent"]].copy()
    unit_core["unit_id"] = unit_core["unit_id"].astype(str)
    park_core = park[["park_seq", "park_area_km2_calc"]].copy()
    park_core["park_seq"] = park_core["park_seq"].astype("int64")
    dist = read_filtered_distance(unit, park)
    dist = dist.merge(unit_core[["unit_id", "unit_pop_total"]], on="unit_id", how="left")
    dist = dist.merge(park_core, on="park_seq", how="left")

    out = unit_core.copy()
    summary_rows: list[dict[str, float]] = []
    for cutoff in cutoffs:
        sub = dist[dist["analysis_distance_km"].between(0, cutoff, inclusive="both")].copy()
        sigma = cutoff / math.sqrt(2 * math.log(100))
        sub["gaussian_weight"] = np.exp(-0.5 * (sub["analysis_distance_km"] / sigma) ** 2)
        sub["weighted_demand"] = sub["unit_pop_total"].fillna(0).clip(lower=0) * sub["gaussian_weight"]
        demand = sub.groupby("park_seq", as_index=False)["weighted_demand"].sum()
        demand = demand.merge(park_core, on="park_seq", how="left")
        demand["supply_demand_ratio"] = np.where(demand["weighted_demand"] > 0, demand["park_area_km2_calc"] / demand["weighted_demand"], np.nan)
        sub = sub.merge(demand[["park_seq", "supply_demand_ratio"]], on="park_seq", how="left")
        sub["weighted_supply"] = sub["supply_demand_ratio"] * sub["gaussian_weight"]
        access = (
            sub.groupby("unit_id", as_index=False)
            .agg(
                accessible_parks=("park_seq", "nunique"),
                access_per_person=("weighted_supply", "sum"),
            )
        )
        metric_col = f"gaussian_2sfca_{int(cutoff)}km_area_km2_per_10k"
        count_col = f"accessible_parks_{int(cutoff)}km"
        access[metric_col] = access["access_per_person"].fillna(0) * 10_000
        out = out.merge(access[["unit_id", "accessible_parks", metric_col]].rename(columns={"accessible_parks": count_col}), on="unit_id", how="left")
        out[metric_col] = out[metric_col].fillna(0)
        out[count_col] = out[count_col].fillna(0).astype(int)
        summary_rows.append({"catchment_km": cutoff, "distance_sigma_km": sigma, "candidate_links": len(sub)})

    out["realized_visits_per_1k_residents"] = np.where(out["unit_pop_total"] > 0, out["unit_total_flow"] / out["unit_pop_total"] * 1_000, np.nan)
    out["realized_visited_parks"] = out["visited_parks"]
    process_summary = pd.DataFrame(summary_rows)
    process_summary.to_csv(MANUSCRIPT_TABLES / "gaussian_2sfca_computation_audit.csv", index=False)
    return out


def _unit_park_overlap_share() -> pd.DataFrame:
    units = gpd.read_file(UNIT_GPKG)[["unit_id", "geometry"]].to_crs(3857)
    parks = gpd.read_file(PARK_SHAPE)[["geometry"]].to_crs(3857)
    units["unit_id"] = units["unit_id"].astype(str)
    units["geometry"] = units.geometry.make_valid()
    parks["geometry"] = parks.geometry.make_valid()
    units["unit_area_m2"] = units.geometry.area

    spatial_index = units.sindex
    overlap_rows: list[pd.DataFrame] = []
    for park_geom in parks.geometry:
        if park_geom is None or park_geom.is_empty:
            continue
        candidate_idx = list(spatial_index.query(park_geom, predicate="intersects"))
        if not candidate_idx:
            continue
        candidates = units.iloc[candidate_idx]
        try:
            intersections = candidates.geometry.intersection(park_geom)
        except Exception:
            intersections = candidates.geometry.buffer(0).intersection(park_geom.buffer(0))
        areas = intersections.area
        keep = areas > 0
        if keep.any():
            overlap_rows.append(
                pd.DataFrame(
                    {
                        "unit_id": candidates.loc[keep, "unit_id"].values,
                        "park_overlap_m2": areas[keep].values,
                    }
                )
            )

    if overlap_rows:
        overlap = pd.concat(overlap_rows).groupby("unit_id", as_index=False)["park_overlap_m2"].sum()
    else:
        overlap = pd.DataFrame(columns=["unit_id", "park_overlap_m2"])
    out = units[["unit_id", "unit_area_m2"]].merge(overlap, on="unit_id", how="left")
    out["park_overlap_m2"] = out["park_overlap_m2"].fillna(0)
    out["park_overlap_share"] = (out["park_overlap_m2"] / out["unit_area_m2"]).clip(upper=1)
    return out[["unit_id", "unit_area_m2", "park_overlap_m2", "park_overlap_share"]]


def render_accessibility_comparison(metrics: pd.DataFrame) -> None:
    units = pd.read_parquet(TABLES / "unit_visit_summary.parquet")[
        ["unit_id", "unit_centroid_lon", "unit_centroid_lat", "unit_pop_total", "unit_total_flow"]
    ]
    metrics = metrics[(metrics["unit_pop_total"] > 0) & metrics["realized_visits_per_1k_residents"].notna()].copy()
    access_col = "gaussian_2sfca_5km_area_km2_per_10k"
    metrics["unit_id"] = metrics["unit_id"].astype(str)
    units["unit_id"] = units["unit_id"].astype(str)
    metrics = metrics.merge(units, on="unit_id", how="left", suffixes=("", "_unit"))
    metrics["unit_pop_total"] = metrics["unit_pop_total"].fillna(metrics["unit_pop_total_unit"])
    metrics["unit_total_flow"] = metrics["unit_total_flow"].fillna(metrics["unit_total_flow_unit"])
    metrics = metrics.merge(_unit_park_overlap_share(), on="unit_id", how="left")
    metrics["park_overlap_share"] = metrics["park_overlap_share"].fillna(0)
    metrics["is_park_dominated_origin"] = metrics["park_overlap_share"] >= PARK_DOMINATED_ORIGIN_SHARE

    audit_cols = [
        "unit_id",
        "unit_pop_total",
        "unit_total_flow",
        "unit_area_m2",
        "park_overlap_m2",
        "park_overlap_share",
        "is_park_dominated_origin",
        access_col,
        "realized_visits_per_1k_residents",
    ]
    metrics[audit_cols].sort_values("park_overlap_share", ascending=False).to_csv(
        MANUSCRIPT_TABLES / "final_fig07_origin_unit_park_overlap_audit.csv",
        index=False,
    )

    metrics = metrics[~metrics["is_park_dominated_origin"]].copy()
    access_cols = [c for c in metrics.columns if c.startswith("gaussian_2sfca_") and c.endswith("_area_km2_per_10k")]
    sensitivity_rows: list[dict[str, float]] = []
    for col in access_cols:
        cutoff = float(col.split("_")[2].replace("km", ""))
        df = metrics[[col, "realized_visits_per_1k_residents"]].replace([np.inf, -np.inf], np.nan).dropna()
        df = df[(df[col] >= 0) & (df["realized_visits_per_1k_residents"] >= 0)]
        sensitivity_rows.append(
            {
                "catchment_km": cutoff,
                "pearson": df[col].corr(df["realized_visits_per_1k_residents"]),
                "spearman": df[col].rank(method="average").corr(df["realized_visits_per_1k_residents"].rank(method="average")),
                "units": len(df),
                "access_p50": df[col].median(),
                "realized_p50": df["realized_visits_per_1k_residents"].median(),
            }
        )
    sens = pd.DataFrame(sensitivity_rows).sort_values("catchment_km")
    sens.to_csv(MANUSCRIPT_TABLES / "final_fig07_filtered_gaussian_2sfca_sensitivity.csv", index=False)
    metrics["potential_rank_pct"] = metrics[access_col].rank(pct=True, method="average")
    metrics["realized_rank_pct"] = metrics["realized_visits_per_1k_residents"].rank(pct=True, method="average")
    metrics["rank_gap"] = metrics["realized_rank_pct"] - metrics["potential_rank_pct"]
    metrics["log_access"] = np.log10(metrics[access_col].clip(lower=1e-6))
    metrics["log_realized"] = np.log10(metrics["realized_visits_per_1k_residents"].clip(lower=1e-3))
    access_med = metrics[access_col].median()
    realized_med = metrics["realized_visits_per_1k_residents"].replace([np.inf, -np.inf], np.nan).median()
    metrics["access_realization_type"] = np.select(
        [
            (metrics[access_col] >= access_med) & (metrics["realized_visits_per_1k_residents"] >= realized_med),
            (metrics[access_col] >= access_med) & (metrics["realized_visits_per_1k_residents"] < realized_med),
            (metrics[access_col] < access_med) & (metrics["realized_visits_per_1k_residents"] >= realized_med),
            (metrics[access_col] < access_med) & (metrics["realized_visits_per_1k_residents"] < realized_med),
        ],
        ["High potential and high observed", "High potential but low observed", "Low potential but high observed", "Low potential and low observed"],
        default="Not classified",
    )
    metrics[["unit_id", access_col, "realized_visits_per_1k_residents", "park_overlap_share", "access_realization_type"]].sort_values("unit_id").to_csv(
        MANUSCRIPT_TABLES / "fig07_origin_classification_audit.csv", index=False,
    )
    pd.DataFrame([{"access_cutoff_km": 5, "potential_median": access_med,
                   "realized_median": realized_med, "included_origins": len(metrics),
                   "excluded_overlap_threshold": PARK_DOMINATED_ORIGIN_SHARE}]).to_csv(
        MANUSCRIPT_TABLES / "fig07_classification_thresholds.csv", index=False,
    )

    type_order = [
        "High potential and high observed",
        "High potential but low observed",
        "Low potential but high observed",
        "Low potential and low observed",
    ]
    type_short = {
        "High potential and high observed": "High potential\nHigh realized",
        "High potential but low observed": "High potential\nLow realized",
        "Low potential but high observed": "Low potential\nHigh realized",
        "Low potential and low observed": "Low potential\nLow realized",
    }
    type_legend = {
        "High potential and high observed": "High potential / high realized",
        "High potential but low observed": "High potential / low realized",
        "Low potential but high observed": "Low potential / high realized",
        "Low potential and low observed": "Low potential / low realized",
    }
    type_colors = {
        "High potential and high observed": COLORS["olive_base"],
        "High potential but low observed": COLORS["gold_base"],
        "Low potential but high observed": COLORS["blue_base"],
        "Low potential and low observed": COLORS["neutral_light"],
    }
    mismatch = metrics[metrics["access_realization_type"].isin(type_order)].copy()
    type_summary = (
        mismatch.groupby("access_realization_type", observed=True)
        .agg(origins=("unit_id", "nunique"), population=("unit_pop_total", "sum"), visits=("unit_total_flow", "sum"))
        .reindex(type_order)
        .reset_index()
    )
    type_summary["origin_share"] = type_summary["origins"] / type_summary["origins"].sum()
    type_summary["population_share"] = type_summary["population"] / type_summary["population"].sum()
    type_summary["visit_share"] = type_summary["visits"] / type_summary["visits"].sum()
    type_summary["label"] = type_summary["access_realization_type"].map(type_short)
    type_summary.to_csv(MANUSCRIPT_TABLES / "final_fig07_mismatch_category_shares.csv", index=False)

    park_type_label_map = {
        "社区公园": "Community",
        "游园": "Small garden",
        "综合公园": "Comprehensive",
        "专类公园": "Specialized",
        "生态公园": "Ecological",
        "自然（类）公园": "Nature-like",
        "历史名园": "Historic",
    }
    park_type_order = ["Community", "Small garden", "Comprehensive", "Specialized", "Ecological", "Nature-like", "Historic"]
    distance_bins = [-0.001, 1, 1.5, 3, 5, 10, 20, 40, np.inf]
    distance_labels = ["0-1", "1-1.5", "1.5-3", "3-5", "5-10", "10-20", "20-40", "40+"]
    distance_midpoints = np.array([0.5, 1.25, 2.25, 4.0, 7.5, 15.0, 30.0, 50.0])
    od_distance = pd.read_parquet(
        TABLES / "od_pair_aggregate_features.parquet",
        columns=["park_seq", "park_type", "total_flow", "osm_network_distance_km"],
    )
    od_distance = od_distance.replace([np.inf, -np.inf], np.nan).dropna(subset=["park_seq", "total_flow", "osm_network_distance_km"])
    od_distance = od_distance[(od_distance["total_flow"] >= 0) & (od_distance["osm_network_distance_km"] >= 0)].copy()
    od_distance["distance_bin"] = pd.cut(od_distance["osm_network_distance_km"], distance_bins, labels=distance_labels, include_lowest=True)
    empirical_decay = (
        od_distance.groupby("distance_bin", observed=False)
        .agg(total_flow=("total_flow", "sum"), od_pairs=("total_flow", "size"), mean_pair_flow=("total_flow", "mean"))
        .reset_index()
    )
    empirical_decay["distance_midpoint_km"] = distance_midpoints
    empirical_decay["flow_share"] = empirical_decay["total_flow"] / empirical_decay["total_flow"].sum()
    empirical_decay["mean_pair_flow_index"] = empirical_decay["mean_pair_flow"] / empirical_decay["mean_pair_flow"].max()
    sigma_5km = 5.0 / np.sqrt(2 * np.log(100))
    empirical_decay["gaussian_5km_weight"] = np.where(
        empirical_decay["distance_midpoint_km"] <= 5,
        np.exp(-0.5 * (empirical_decay["distance_midpoint_km"] / sigma_5km) ** 2),
        0,
    )
    empirical_decay["gaussian_5km_index"] = empirical_decay["gaussian_5km_weight"] / empirical_decay["gaussian_5km_weight"].max()
    empirical_decay.to_csv(MANUSCRIPT_TABLES / "final_fig07_empirical_distance_decay_vs_gaussian.csv", index=False)

    def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantiles: list[float]) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        weights = np.asarray(weights, dtype=float)
        mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
        if not mask.any():
            return np.full(len(quantiles), np.nan)
        values = values[mask]
        weights = weights[mask]
        order = np.argsort(values)
        values = values[order]
        weights = weights[order]
        cdf = np.cumsum(weights) / weights.sum()
        return np.interp(quantiles, cdf, values)

    service_rows = []
    for (park_seq, park_type), group in od_distance.groupby(["park_seq", "park_type"], observed=True):
        p95 = weighted_quantile(group["osm_network_distance_km"].to_numpy(), group["total_flow"].to_numpy(), [0.95])[0]
        service_rows.append(
            {
                "park_seq": park_seq,
                "park_type": park_type,
                "park_type_label": park_type_label_map.get(park_type, str(park_type)),
                "p95_service_radius_km": p95,
            }
        )
    park_p95 = pd.DataFrame(service_rows)
    park_p95["type_order"] = park_p95["park_type_label"].map({name: i for i, name in enumerate(park_type_order)})
    park_p95 = park_p95.sort_values(["type_order", "p95_service_radius_km"])
    park_p95_summary = (
        park_p95.groupby("park_type_label", observed=True)
        .agg(parks=("park_seq", "nunique"), mean_p95_km=("p95_service_radius_km", "mean"), median_p95_km=("p95_service_radius_km", "median"))
        .reindex(park_type_order)
        .reset_index()
    )
    park_p95.to_csv(MANUSCRIPT_TABLES / "final_fig07_park_p95_service_radius.csv", index=False)
    park_p95_summary.to_csv(MANUSCRIPT_TABLES / "final_fig07_park_p95_service_radius_by_type.csv", index=False)

    unit_polygons = gpd.read_file(UNIT_GPKG)[["unit_id", "geometry"]]
    unit_polygons["unit_id"] = unit_polygons["unit_id"].astype(str)
    map_units = unit_polygons.merge(
        metrics[
            [
                "unit_id",
                access_col,
                "realized_visits_per_1k_residents",
                "potential_rank_pct",
                "realized_rank_pct",
                "rank_gap",
                "access_realization_type",
            ]
        ],
        on="unit_id",
        how="inner",
    ).to_crs(3857)

    rings_m = gpd.read_file(RING_SHAPE).to_crs(3857) if RING_SHAPE.exists() else gpd.GeoDataFrame()

    def overlay_rings(ax, label_rings: bool = False) -> None:
        if rings_m.empty:
            return
        rings_m.boundary.plot(
            ax=ax,
            color=COLORS["neutral_dark"],
            linewidth=0.52,
            alpha=0.48,
            zorder=9,
        )
        if not label_rings:
            return
        for row in rings_m.itertuples(index=False):
            minx, miny, maxx, maxy = row.geometry.bounds
            ring_name = str(row.ring)
            label_frac = {"2ring": 0.72, "3ring": 0.61, "4ring": 0.50, "5ring": 0.39, "6ring": 0.28}.get(ring_name, 0.5)
            ax.text(
                maxx + 1600,
                miny + (maxy - miny) * label_frac,
                ring_name.replace("ring", "R"),
                fontsize=6.8,
                color=COLORS["neutral_dark"],
                va="center",
                ha="left",
                zorder=10,
            )

    def finish_map(ax) -> None:
        ax.set_axis_off()
        ax.set_aspect("equal")

    def plot_mismatch_map(ax, legend_ax) -> None:
        map_units.plot(
            ax=ax,
            color=map_units["access_realization_type"].map(type_colors).fillna(COLORS["neutral_light"]),
            linewidth=0,
            edgecolor="none",
            rasterized=True,
        )
        overlay_rings(ax)
        finish_map(ax)
        handles = [Patch(facecolor=type_colors[name], edgecolor=COLORS["neutral_dark"], label=type_legend[name]) for name in type_order]
        ring_handle = Line2D([0], [0], color=COLORS["neutral_dark"], linewidth=0.7, alpha=0.55, label="Ring roads (2R-6R)")
        boundary = gpd.read_file(BEIJING_BOUNDARY_SHAPE).to_crs(map_units.crs)
        boundary.boundary.plot(ax=ax, color=TOKENS["ink"], linewidth=1.35, zorder=10)
        map_bounds = map_units.total_bounds
        boundary_bounds = boundary.total_bounds
        min_x, min_y = np.minimum(map_bounds[:2], boundary_bounds[:2])
        max_x, max_y = np.maximum(map_bounds[2:], boundary_bounds[2:])
        pad_x, pad_y = 0.016 * (max_x - min_x), 0.016 * (max_y - min_y)
        ax.set_xlim(min_x - pad_x, max_x + pad_x)
        ax.set_ylim(min_y - pad_y, max_y + pad_y)
        city_handle = Line2D([0], [0], color=TOKENS["ink"], linewidth=1.35, label="Beijing boundary")
        legend_ax.set_axis_off()
        legend_ax.legend(
            handles=[*handles[:2], city_handle, *handles[2:], *([ring_handle] if not rings_m.empty else [])],
            loc="center", ncol=2, frameon=False, prop={"family": "Arial", "size": 15.5},
            handlelength=1.35, handletextpad=0.5, columnspacing=1.05, labelspacing=0.36,
        )

    def style_accessibility_axis(ax, label: str) -> None:
        ax.set_facecolor("none")
        clean_axis(ax, grid_axis=None)
        for side in ("left", "bottom"):
            spine = ax.spines[side]
            spine.set_color(TOKENS["axis"])
            spine.set_linewidth(1.35)
        ax._scidata_tick_min = 16.2
        ax.tick_params(
            axis="both", which="major", direction="out", bottom=True, left=True,
            labelsize=16.2, length=5.0, width=1.35, pad=4,
        )
        if label == "a":
            ax._scidata_xtick_min = 14.5
            ax.tick_params(axis="x", labelsize=ax._scidata_xtick_min)
        for text in [*ax.get_xticklabels(), *ax.get_yticklabels(), ax.xaxis.label, ax.yaxis.label]:
            text.set_fontfamily("Arial")
            text.set_fontweight("bold")
        for text in (ax.xaxis.label, ax.yaxis.label):
            text.set_fontsize(16.5)

    def plot_sensitivity(ax, label: str) -> None:
        ax.plot(sens["catchment_km"], sens["spearman"], marker="o", color=COLORS["blue_mid"], linewidth=1.95, label="Spearman")
        ax.set_xlabel("Gaussian catchment cutoff (km)")
        ax.set_ylabel("Spearman with\nrealized visits")
        ax.set_ylim(0, max(0.55, sens["spearman"].max() + 0.05))
        ax.set_xticks(sens["catchment_km"])
        style_accessibility_axis(ax, label)

    def plot_empirical_decay(ax, label: str) -> None:
        x = np.arange(len(empirical_decay))
        ax.plot(x, empirical_decay["mean_pair_flow_index"], marker="o", color=COLORS["blue_mid"], linewidth=1.95, label="Observed mean OD flow")
        ax.plot(x, empirical_decay["gaussian_5km_index"], color=COLORS["orange_mid"], linewidth=1.85, linestyle="--", label="Gaussian 5 km weight")
        ax.set_xticks(x)
        ax.set_xticklabels(empirical_decay["distance_bin"].astype(str), rotation=30, ha="right", rotation_mode="anchor")
        ax.set_ylabel("Relative intensity")
        ax.set_xlabel("OSM network distance bin (km)")
        ax.set_ylim(-0.03, 1.08)
        style_accessibility_axis(ax, label)
        ax.legend(
            frameon=False, prop={"family": "Arial", "size": 14.0}, loc="upper right",
            handlelength=1.45, handletextpad=0.45,
        )

    def plot_service_radius(ax, label: str) -> None:
        rng = np.random.default_rng(202607)
        for idx, type_name in enumerate(park_type_order):
            vals = park_p95.loc[park_p95["park_type_label"].eq(type_name), "p95_service_radius_km"].replace([np.inf, -np.inf], np.nan).dropna()
            if vals.empty:
                continue
            jitter = rng.normal(0, 0.055, len(vals))
            ax.scatter(vals.clip(upper=90), np.full(len(vals), idx) + jitter, s=10, color=COLORS["neutral_mid"], alpha=0.34, linewidth=0)
            ax.scatter(vals.mean(), idx, s=46, color=COLORS["orange_mid"], edgecolor=COLORS["neutral_dark"], linewidth=0.5, zorder=5)
        ax.set_yticks(np.arange(len(park_type_order)))
        ax.set_yticklabels(park_type_order)
        ax.invert_yaxis()
        # Leave room for the in-panel legend above the first park-type row.
        ax.set_ylim(top=min(ax.get_ylim()[1], -1.42))
        ax.set_xlabel("Park P95 service radius (km)")
        ax.set_xlim(0, min(95, max(45, park_p95["p95_service_radius_km"].quantile(0.98) * 1.08)))
        style_accessibility_axis(ax, label)
        handles = [
            Line2D([], [], marker="o", linestyle="none", markerfacecolor=COLORS["neutral_mid"],
                   markeredgecolor="none", alpha=0.55, markersize=5.5, label="Parks"),
            Line2D([], [], marker="o", linestyle="none", markerfacecolor=COLORS["orange_mid"],
                   markeredgecolor=COLORS["neutral_dark"], markeredgewidth=0.5, markersize=6.8,
                   label="Park type mean"),
        ]
        ax.legend(
            handles=handles, loc="upper right", ncol=2,
            frameon=False, prop={"family": "Arial", "size": 13.0},
            handlelength=0.9, handletextpad=0.45, columnspacing=1.2, borderaxespad=0.35, borderpad=0.2,
        )

    note = (
        "Potential access uses Gaussian 2SFCA park area per 10k residents; realized use is cumulative origin-side "
        "visitation per 1,000 residents over 400 days. Origin units with >=90% park-area overlap are excluded before "
        "rank and mismatch classification."
    )

    fig = plt.figure(figsize=(13.8, 9.7), facecolor=TOKENS["surface"])
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.95], wspace=0.13, left=0.15, right=0.982, bottom=0.088, top=0.96)
    left = gs[0, 0].subgridspec(3, 1, height_ratios=[1.0, 1.1, 0.88], hspace=0.49)
    right = gs[0, 1].subgridspec(2, 1, height_ratios=[9.05, 0.95], hspace=0.03)
    plot_empirical_decay(fig.add_subplot(left[0, 0]), "a")
    plot_service_radius(fig.add_subplot(left[1, 0]), "b")
    plot_sensitivity(fig.add_subplot(left[2, 0]), "d")
    plot_mismatch_map(
        fig.add_subplot(right[0, 0]),
        legend_ax=fig.add_subplot(right[1, 0]),
    )
    fig.suptitle("Empirical service distance and potential-realized accessibility mismatch", x=0.02, y=0.985, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.02, 0.025, note, ha="left", va="bottom", fontsize=8.2, color=TOKENS["muted"])
    save_manuscript_plot(fig, "accessibility_realization")


def build_accessibility_outputs() -> None:
    unit = pd.read_parquet(TABLES / "unit_visit_summary.parquet")
    park = pd.read_parquet(TABLES / "park_visit_summary.parquet")
    metrics = compute_gaussian_2sfca(unit, park)
    render_accessibility_comparison(metrics)
