"""Map the observed origin–destination network and representative parks."""

from __future__ import annotations


import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch, Rectangle

from .paths import (
    BEIJING_BOUNDARY_SHAPE,
    PARK_SHAPE,
    RING_SHAPE,
    MANUSCRIPT_PLOTS,
    SUPPORT_TABLES,
    TABLES,
    UNIT_GPKG,
)
from .plotting import COLORS, TOKENS, save_figure


MAP_CRS = 32650


COVERAGE_COLUMNS = [
    "unit_id", "park_seq", "total_flow", "unit_centroid_lon", "unit_centroid_lat",
    "park_centroid_lon_calc", "park_centroid_lat_calc", "osm_network_distance_km",
    "park_name", "park_type", "park_level",
]


TYPE_ORDER = ["社区公园", "游园", "综合公园", "专类公园", "生态公园", "自然（类）公园", "历史名园"]


PARK_TYPE_LABELS = {
    "社区公园": "Community",
    "游园": "Small garden",
    "综合公园": "Comprehensive",
    "专类公园": "Specialized",
    "生态公园": "Ecological",
    "自然（类）公园": "Nature-like",
    "历史名园": "Historic",
}


TYPE_COLORS = {
    "Community": COLORS["blue_base"],
    "Small garden": COLORS["gold_base"],
    "Comprehensive": COLORS["olive_base"],
    "Specialized": COLORS["orange_base"],
    "Ecological": COLORS["pink_base"],
    "Nature-like": COLORS["blue_light"],
    "Historic": COLORS["neutral_base"],
}


REPRESENTATIVE_PARK_LABELS = {
    1059: "Badaling Great Wall",
    1: "Summer Palace",
    174: "Chaoyang Park",
    199: "Wangjing SOHO Hequ Park",
    307: "Yuandadu Ruins Park",
    872: "Changping Riverside Forest Park",
    692: "Batong Line Strip Park",
}


LOCAL_RADIUS_KM_BY_TYPE = {
    "Nature-like": 36,
    "Historic": 12,
    "Comprehensive": 14,
    "Community": 8,
    "Specialized": 12,
    "Ecological": 20,
    "Small garden": 10,
}


def park_type_label(series: pd.Series) -> pd.Series:
    return series.map(PARK_TYPE_LABELS).fillna(series.astype(str))


def read_spatial(unit: pd.DataFrame, park: pd.DataFrame) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    units = gpd.read_file(UNIT_GPKG)
    units["unit_id"] = units["unit_id"].astype(str)
    units = units.merge(unit, on="unit_id", how="inner")

    parks = gpd.read_file(PARK_SHAPE)
    parks = parks.rename(columns={"序号": "park_seq", "park_id": "park_seq"})
    parks["park_seq"] = parks["park_seq"].astype(float).astype("int64")
    parks = parks.merge(park, on="park_seq", how="inner")
    parks["park_type_label"] = park_type_label(parks["park_type"])
    return units, parks


def _line_width_from_flow(flow: pd.Series, *, min_width: float = 0.18, max_width: float = 1.8) -> np.ndarray:
    flow = pd.Series(flow, dtype="float64").replace([np.inf, -np.inf], np.nan)
    flow = flow.fillna(flow.median()).clip(lower=0)
    cap = flow.quantile(0.99)
    scaled = flow.clip(upper=cap)
    span = scaled.max() - scaled.min()
    if not np.isfinite(span) or span <= 0:
        return np.full(len(flow), (min_width + max_width) / 2)
    return min_width + (max_width - min_width) * (scaled - scaled.min()) / span


def _edge_segments(edges: pd.DataFrame, *, crs: int = 3857) -> tuple[list[list[tuple[float, float]]], gpd.GeoDataFrame, gpd.GeoDataFrame]:
    origins = gpd.GeoDataFrame(
        edges,
        geometry=gpd.points_from_xy(edges["unit_centroid_lon"], edges["unit_centroid_lat"]),
        crs=4326,
    ).to_crs(crs)
    destinations = gpd.GeoDataFrame(
        edges,
        geometry=gpd.points_from_xy(edges["park_centroid_lon_calc"], edges["park_centroid_lat_calc"]),
        crs=4326,
    ).to_crs(crs)
    segments = [
        [(o.x, o.y), (d.x, d.y)]
        for o, d in zip(origins.geometry.to_numpy(), destinations.geometry.to_numpy())
    ]
    return segments, origins, destinations


def _curved_edge_segments(
    edges: pd.DataFrame,
    *,
    crs: int = 3857,
    steps: int = 28,
    curvature: float = 0.14,
    max_offset: float = 30_000,
) -> tuple[list[np.ndarray], gpd.GeoDataFrame, gpd.GeoDataFrame]:
    _straight, origins, destinations = _edge_segments(edges, crs=crs)
    curved_segments: list[np.ndarray] = []
    for idx, (origin, destination) in enumerate(zip(origins.geometry.to_numpy(), destinations.geometry.to_numpy())):
        p0 = np.array([origin.x, origin.y], dtype=float)
        p2 = np.array([destination.x, destination.y], dtype=float)
        vec = p2 - p0
        dist = float(np.linalg.norm(vec))
        if not np.isfinite(dist) or dist <= 0:
            curved_segments.append(np.vstack([p0, p2]))
            continue
        normal = np.array([-vec[1], vec[0]]) / dist
        sign = -1 if idx % 2 else 1
        control = (p0 + p2) / 2 + normal * sign * min(max_offset, dist * curvature)
        t = np.linspace(0, 1, steps)[:, None]
        curve = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * control + t**2 * p2
        curved_segments.append(curve)
    return curved_segments, origins, destinations


def _add_scale_bar(ax, *, length_km: int = 50, x_frac: float = 0.075, y_frac: float = 0.004) -> None:
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    length = length_km * 1000
    x0 = xlim[0] + (xlim[1] - xlim[0]) * x_frac
    y0 = ylim[0] + (ylim[1] - ylim[0]) * y_frac
    bar_h = (ylim[1] - ylim[0]) * 0.015
    half = length / 2
    ink = TOKENS["axis"]
    for idx, x_start in enumerate([x0, x0 + half]):
        ax.add_patch(
            Rectangle(
                (x_start, y0),
                half,
                bar_h,
                facecolor=ink if idx == 0 else "white",
                edgecolor=ink,
                linewidth=1.35,
                zorder=20,
            )
        )
    for x_tick, label in [(x0, "0"), (x0 + half, f"{length_km / 2:g}"), (x0 + length, f"{length_km} km")]:
        ax.plot([x_tick, x_tick], [y0, y0 + bar_h * 1.45], color=ink, lw=1.35, zorder=21)
        ax.text(
            x_tick,
            y0 + bar_h * 1.8,
            label,
            ha="center",
            va="bottom",
            fontsize=17.2,
            fontfamily="Arial",
            color=ink,
            zorder=21,
        )


def render_spatial_coverage(
    unit: pd.DataFrame, park: pd.DataFrame, od: pd.DataFrame
) -> None:
    units, parks = read_spatial(unit, park)
    units_m = units.to_crs(MAP_CRS)
    parks_m = parks.to_crs(MAP_CRS)
    park_lookup = parks_m.set_index("park_seq")
    beijing_boundary = gpd.read_file(BEIJING_BOUNDARY_SHAPE).to_crs(MAP_CRS)

    edge_cols = COVERAGE_COLUMNS
    top_edges = od.nlargest(20_000, "total_flow")[edge_cols].copy()
    segments, _origins, _destinations = _curved_edge_segments(top_edges, crs=MAP_CRS)
    linewidths = _line_width_from_flow(top_edges["total_flow"], min_width=0.15, max_width=1.75)

    representative = park.copy()
    representative["park_type_label"] = park_type_label(representative["park_type"])
    representative["type_order"] = representative["park_type"].map({name: i for i, name in enumerate(TYPE_ORDER)}).fillna(99).astype(int)
    representative = (
        representative.sort_values(["type_order", "park_total_flow"], ascending=[True, False])
        .groupby("park_type", as_index=False, sort=False)
        .head(1)
        .sort_values("type_order")
        .reset_index(drop=True)
    )
    representative["figure_label"] = representative["park_seq"].map(REPRESENTATIVE_PARK_LABELS).fillna(representative["park_name"])
    representative["panel_no"] = np.arange(1, len(representative) + 1)
    type_audit = (
        park.groupby("park_type", as_index=False)
        .agg(parks=("park_seq", "nunique"), total_flow=("park_total_flow", "sum"))
        .assign(park_type_label=lambda d: park_type_label(d["park_type"]))
    )
    type_audit["type_order"] = type_audit["park_type"].map({name: i for i, name in enumerate(TYPE_ORDER)}).fillna(99).astype(int)
    type_audit = type_audit.sort_values("type_order")
    representative[
        [
            "panel_no",
            "park_seq",
            "figure_label",
            "park_name",
            "park_type",
            "park_type_label",
            "park_level",
            "park_area_km2_calc",
            "park_total_flow",
            "source_units",
        ]
    ].to_csv(SUPPORT_TABLES / "fig02_representative_park_insets.csv", index=False)
    type_audit.to_csv(SUPPORT_TABLES / "fig02_park_type_case_audit.csv", index=False)

    fig = plt.figure(figsize=(13.4, 10.55))
    fig.patch.set_facecolor(TOKENS["surface"])
    gs = fig.add_gridspec(
        4,
        3,
        width_ratios=[0.99, 3.08, 0.99],
        height_ratios=[1, 1, 1, 1],
        left=0.026,
        right=0.974,
        bottom=0.032,
        top=0.968,
        wspace=0.04,
        hspace=0.10,
    )
    inset_positions = {
        1: gs[0, 0],
        2: gs[1, 0],
        3: gs[2, 0],
        4: gs[3, 0],
        5: gs[0, 2],
        6: gs[1, 2],
        7: gs[2, 2],
    }
    ax_main = fig.add_subplot(gs[:, 1])
    inset_axes = {panel_no: fig.add_subplot(pos) for panel_no, pos in inset_positions.items()}
    ax_note = fig.add_subplot(gs[3, 2])
    ax_note.axis("off")

    units_m.plot(ax=ax_main, facecolor=COLORS["neutral_xlight"], edgecolor=COLORS["neutral_light"], linewidth=0.03, alpha=0.78, rasterized=True)
    units_m.boundary.plot(ax=ax_main, color=COLORS["neutral_base"], linewidth=0.05, alpha=0.28, rasterized=True)
    collection = LineCollection(
        segments,
        colors=COLORS["orange_mid"],
        linewidths=linewidths,
        alpha=0.27,
        zorder=3,
    )
    collection.set_rasterized(True)
    ax_main.add_collection(collection)
    if RING_SHAPE.exists():
        rings_m = gpd.read_file(RING_SHAPE).to_crs(MAP_CRS)
        rings_m.boundary.plot(
            ax=ax_main,
            color=COLORS["neutral_dark"],
            linewidth=0.62,
            alpha=0.62,
            zorder=5,
        )
    parks_m.plot(ax=ax_main, facecolor=COLORS["olive_base"], edgecolor=COLORS["olive_mid"], linewidth=0.13, alpha=0.36, zorder=4, rasterized=True)
    park_points = parks_m.geometry.centroid
    ax_main.scatter(
        park_points.x,
        park_points.y,
        s=6,
        c=COLORS["olive_mid"],
        edgecolor="none",
        linewidth=0,
        alpha=0.88,
        zorder=6,
        rasterized=True,
    )
    beijing_boundary.boundary.plot(ax=ax_main, color=TOKENS["axis"], linewidth=1.65, zorder=9)
    rep_m = gpd.GeoDataFrame(
        representative,
        geometry=gpd.points_from_xy(representative["park_centroid_lon_calc"], representative["park_centroid_lat_calc"]),
        crs=4326,
    ).to_crs(MAP_CRS)
    ax_main.scatter(
        rep_m.geometry.x,
        rep_m.geometry.y,
        marker="*",
        s=245,
        c=COLORS["gold_base"],
        edgecolor=COLORS["neutral_dark"],
        linewidth=0.9,
        zorder=11,
    )
    minx, miny, maxx, maxy = beijing_boundary.total_bounds
    pad_x = (maxx - minx) * 0.012
    pad_y = (maxy - miny) * 0.012
    ax_main.set_xlim(minx - pad_x, maxx + pad_x)
    ax_main.set_ylim(miny - pad_y, maxy + pad_y)
    ax_main.set_aspect("equal")
    ax_main.set_axis_off()
    _add_scale_bar(ax_main, length_km=50, x_frac=0.64, y_frac=0.020)

    def plot_local_network(ax, park_row: pd.Series) -> None:
        park_seq = int(park_row["park_seq"])
        park_type_label = park_row["park_type_label"]
        radius_km = LOCAL_RADIUS_KM_BY_TYPE.get(park_type_label, 12)
        radius_m = radius_km * 1000
        center = park_lookup.loc[park_seq].geometry.centroid
        x0, y0 = center.x, center.y
        local_edges = od.loc[
            (od["park_seq"].astype("int64") == park_seq)
            & od["osm_network_distance_km"].replace([np.inf, -np.inf], np.nan).le(radius_km * 1.7),
            edge_cols,
        ].nlargest(220, "total_flow")
        if len(local_edges) < 40:
            local_edges = od.loc[od["park_seq"].astype("int64") == park_seq, edge_cols].nlargest(220, "total_flow")
        local_segments, local_origins, _local_dest = _curved_edge_segments(
            local_edges,
            crs=MAP_CRS,
            curvature=0.16,
            max_offset=22_000,
        )
        xmin, xmax = x0 - radius_m, x0 + radius_m
        ymin, ymax = y0 - radius_m, y0 + radius_m

        nearby_units = units_m.cx[xmin:xmax, ymin:ymax]
        if not nearby_units.empty:
            nearby_units.plot(
                ax=ax,
                facecolor=COLORS["neutral_xlight"],
                edgecolor=COLORS["neutral_light"],
                linewidth=0.06,
                alpha=0.55,
                rasterized=True,
            )

        nearby_parks = parks_m.cx[xmin:xmax, ymin:ymax]
        if not nearby_parks.empty:
            nearby_parks.plot(
                ax=ax,
                facecolor=COLORS["olive_base"],
                edgecolor=COLORS["olive_mid"],
                linewidth=0.10,
                alpha=0.30,
                zorder=1,
                rasterized=True,
            )

        origin_unit_ids = set(local_edges["unit_id"].astype(str))
        origin_units = units_m.loc[units_m["unit_id"].isin(origin_unit_ids)]
        if not origin_units.empty:
            origin_units.plot(
                ax=ax,
                facecolor=COLORS["blue_xlight"],
                edgecolor=COLORS["blue_dark"],
                linewidth=0.28,
                alpha=0.78,
                zorder=2,
                rasterized=True,
            )

        center_park = park_lookup.loc[[park_seq]]
        center_park.plot(
            ax=ax,
            facecolor=COLORS["olive_base"],
            edgecolor=COLORS["olive_mid"],
            linewidth=0.45,
            alpha=0.62,
            zorder=6,
            rasterized=True,
        )

        if local_segments:
            local_width = _line_width_from_flow(local_edges["total_flow"], min_width=0.28, max_width=2.05)
            local_collection = LineCollection(
                local_segments,
                colors=COLORS["orange_mid"],
                linewidths=local_width,
                alpha=0.50,
                zorder=4,
            )
            local_collection.set_rasterized(True)
            ax.add_collection(local_collection)
            ax.scatter(
                local_origins.geometry.x,
                local_origins.geometry.y,
                s=8,
                c=COLORS["blue_base"],
                alpha=0.76,
                edgecolor="none",
                linewidth=0,
                zorder=7,
                rasterized=True,
            )
        ax.scatter(
            [x0],
            [y0],
            marker="*",
            s=92,
            c=TYPE_COLORS.get(park_type_label, COLORS["olive_base"]),
            edgecolor=COLORS["neutral_dark"],
            linewidth=0.75,
            zorder=8,
        )
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(TOKENS["axis"])
            spine.set_linewidth(0.75)

    for park_row in representative.to_dict(orient="records"):
        park_seq = int(park_row["park_seq"])
        panel_no = int(park_row["panel_no"])
        if panel_no not in inset_axes:
            continue
        ax = inset_axes[panel_no]
        plot_local_network(ax, pd.Series(park_row))
        center = park_lookup.loc[park_seq].geometry.centroid
        target_xy = (1.0, 0.5) if inset_positions[panel_no].colspan.stop <= 1 else (0.0, 0.5)
        con = ConnectionPatch(
            xyA=(center.x, center.y),
            coordsA=ax_main.transData,
            xyB=target_xy,
            coordsB=ax.transAxes,
            arrowstyle="-",
            linestyle=(0, (3, 3)),
            linewidth=0.9,
            color=COLORS["neutral_mid"],
            alpha=0.72,
            zorder=2,
        )
        fig.add_artist(con)

    line_handle = Line2D([0], [0], color=COLORS["orange_mid"], lw=2.8, alpha=0.75, label="Observed OD flow")
    origin_handle = Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor=COLORS["blue_base"],
        markeredgecolor="none",
        markersize=9,
        label="Origin centroids",
    )
    origin_area_handle = Patch(
        facecolor=COLORS["blue_xlight"],
        edgecolor=COLORS["blue_dark"],
        linewidth=1.0,
        label="Origin boundaries",
    )
    park_handle = Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor=COLORS["olive_mid"],
        markeredgecolor="none",
        markersize=9,
        label="Park destinations",
    )
    selected_handle = Line2D(
        [0],
        [0],
        marker="*",
        color="none",
        markerfacecolor=COLORS["gold_base"],
        markeredgecolor=COLORS["neutral_dark"],
        markersize=13,
        label="Example parks",
    )
    ax_note.legend(
        handles=[line_handle, origin_area_handle, origin_handle, park_handle, selected_handle],
        loc="center left",
        bbox_to_anchor=(0.02, 0.50),
        frameon=False,
        prop=FontProperties(family="Arial", size=16.2),
        ncol=1,
        labelspacing=0.50,
        handlelength=1.45,
        handletextpad=0.50,
        borderaxespad=0.0,
    )

    save_figure(fig, MANUSCRIPT_PLOTS / "spatial_coverage_od_network")


def render_coverage_from_tables() -> None:
    unit = pd.read_parquet(TABLES / "unit_visit_summary.parquet")
    park = pd.read_parquet(TABLES / "park_visit_summary.parquet")
    od = pd.read_parquet(TABLES / "od_pair_aggregate_features.parquet", columns=COVERAGE_COLUMNS)
    unit["unit_id"] = unit["unit_id"].astype(str)
    od["unit_id"] = od["unit_id"].astype(str)
    render_spatial_coverage(unit, park, od)
