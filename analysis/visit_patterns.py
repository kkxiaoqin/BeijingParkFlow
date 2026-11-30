"""Summarize event windows, distance decay and flow-weighted service radii."""

from __future__ import annotations


import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .paths import MANUSCRIPT_TABLES, TABLES
from .plotting import (
    COLORS,
    TOKENS,
    add_panel_label,
    clean_axis,
    format_date_axis,
    format_fraction_axis,
    save_manuscript_plot,
)


def render_event_patterns() -> None:
    park_day = pd.read_parquet(TABLES / "park_daily_metrics.parquet")
    daily = pd.read_parquet(TABLES / "daily_network_metrics.parquet")
    park_day["date"] = pd.to_datetime(park_day["date"])
    daily["date"] = pd.to_datetime(daily["date"])

    type_order = ["社区公园", "游园", "综合公园", "专类公园", "生态公园", "自然（类）公园", "历史名园"]
    park_type_label = {
        "社区公园": "Community",
        "游园": "Small garden",
        "综合公园": "Comprehensive",
        "专类公园": "Specialized",
        "生态公园": "Ecological",
        "自然（类）公园": "Nature-like",
        "历史名园": "Historic",
    }
    type_colors = {
        "Community": COLORS["blue_base"],
        "Small garden": COLORS["gold_base"],
        "Comprehensive": COLORS["olive_base"],
        "Specialized": COLORS["orange_base"],
        "Ecological": COLORS["pink_base"],
        "Nature-like": COLORS["blue_light"],
        "Historic": COLORS["neutral_base"],
    }
    level_order = ["一级", "二级", "三级", "四级", "市级", "国家级"]
    level_label = {
        "一级": "Level 1",
        "二级": "Level 2",
        "三级": "Level 3",
        "四级": "Level 4",
        "市级": "Municipal",
        "国家级": "National",
    }

    park_day["park_type_label"] = park_day["park_type"].map(park_type_label).fillna(park_day["park_type"].astype(str))
    park_day["park_level_label"] = park_day["park_level"].map(level_label).fillna(park_day["park_level"].astype(str))
    type_daily = (
        park_day.groupby(["date", "park_type", "park_type_label"], as_index=False)
        .agg(daily_visits=("park_daily_total_flow", "sum"), active_od_edges=("active_edges", "sum"), n_parks=("park_seq", "nunique"))
    )
    type_daily["type_order"] = type_daily["park_type"].map({v: i for i, v in enumerate(type_order)})
    type_daily = type_daily.sort_values(["type_order", "date"])
    type_daily["visits_7d"] = type_daily.groupby("park_type_label")["daily_visits"].transform(lambda s: s.rolling(7, min_periods=1, center=True).mean())
    type_daily["active_edges_7d"] = type_daily.groupby("park_type_label")["active_od_edges"].transform(lambda s: s.rolling(7, min_periods=1, center=True).mean())
    type_daily.to_csv(MANUSCRIPT_TABLES / "final_fig03_park_type_daily_dynamics.csv", index=False)

    level_daily = (
        park_day.groupby(["date", "park_level", "park_level_label"], as_index=False)
        .agg(daily_visits=("park_daily_total_flow", "sum"))
    )
    level_daily["level_order"] = level_daily["park_level"].map({v: i for i, v in enumerate(level_order)})
    total_by_date = level_daily.groupby("date")["daily_visits"].transform("sum")
    level_daily["visit_share"] = level_daily["daily_visits"] / total_by_date
    level_daily = level_daily.sort_values(["level_order", "date"])
    level_daily["visit_share_7d"] = level_daily.groupby("park_level_label")["visit_share"].transform(lambda s: s.rolling(7, min_periods=1, center=True).mean())
    level_daily.to_csv(MANUSCRIPT_TABLES / "final_fig03_park_level_daily_share.csv", index=False)

    event_spans = [
        ("May Day", "2025-05-01", "2025-05-05"),
        ("National Day", "2025-10-01", "2025-10-07"),
        ("Spring Festival", "2026-02-16", "2026-02-23"),
        ("Qingming", "2026-04-04", "2026-04-06"),
    ]
    daily_context = daily[["date", "mean_park_precipitation_sum", "mean_park_temperature_2m_mean"]].copy()
    type_daily = type_daily.merge(daily_context, on="date", how="left").reset_index(drop=True)
    event_masks: dict[str, pd.Series] = {}
    for label, start, end in event_spans:
        event_masks[label] = (type_daily["date"] >= pd.Timestamp(start)) & (type_daily["date"] <= pd.Timestamp(end))
    event_masks["Heavy rain"] = type_daily["mean_park_precipitation_sum"] >= 10
    event_masks["High temperature"] = type_daily["mean_park_temperature_2m_mean"] >= 30

    baseline = type_daily.groupby("park_type_label")["daily_visits"].median()
    event_rows = []
    event_audit = []
    dates_by_event = {event: (start, end) for event, start, end in event_spans}
    for type_name, type_group in type_daily.groupby("park_type_label"):
        row = {"park_type_label": type_name}
        for event_name in ["May Day", "National Day", "Spring Festival", "Qingming", "Heavy rain", "High temperature"]:
            mask = event_masks[event_name].loc[type_group.index]
            value = type_group.loc[mask, "daily_visits"].mean()
            row[event_name] = value / baseline.loc[type_name] if pd.notna(value) and baseline.loc[type_name] > 0 else np.nan
            if event_name in dates_by_event:
                start, end = dates_by_event[event_name]
                event_audit.append({
                    "park_type": type_name, "event": event_name, "window_start": start, "window_end": end,
                    "observed_window_days": int(mask.sum()), "mean_daily_visits_in_window": value,
                    "type_median_daily_visits_full_window": baseline.loc[type_name], "ratio": row[event_name],
                })
        event_rows.append(row)
    event_matrix = pd.DataFrame(event_rows).set_index("park_type_label")
    event_matrix = event_matrix.reindex([park_type_label[t] for t in type_order])
    event_display_columns = ["May Day", "National Day", "Spring Festival", "Qingming"]
    event_matrix_display = event_matrix[event_display_columns].copy()
    event_matrix_display.to_csv(MANUSCRIPT_TABLES / "final_fig03_event_window_ratio_matrix.csv")
    pd.DataFrame(event_audit).to_csv(MANUSCRIPT_TABLES / "fig03c_event_window_audit.csv", index=False)

    focal_spans = {
        "National Day": ("2025-10-01", "2025-10-07"),
        "Spring Festival": ("2026-02-16", "2026-02-23"),
    }

    def add_focal_boxes(
        ax,
        *,
        pad_days: int = 2,
        annotation_spacing_days: int = 0,
        box_y0: float = -0.035,
        box_height: float = 1.07,
        annotation_y: float = 1.055,
    ) -> None:
        for label, (start, end) in focal_spans.items():
            x0 = mdates.date2num(pd.Timestamp(start) - pd.Timedelta(days=pad_days))
            x1 = mdates.date2num(pd.Timestamp(end) + pd.Timedelta(days=pad_days))
            rect = Rectangle(
                (x0, box_y0),
                x1 - x0,
                box_height,
                transform=ax.get_xaxis_transform(),
                fill=False,
                edgecolor="#B42318",
                linestyle=(0, (3, 2)),
                linewidth=1.1,
                zorder=8,
                clip_on=False,
            )
            ax.add_patch(rect)
            offset = -annotation_spacing_days if label == "National Day" else annotation_spacing_days
            ax.text(
                (x0 + x1) / 2 + offset,
                annotation_y,
                f"{start[:4]}\n{label}",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=12.0,
                fontfamily="Arial",
                fontweight="normal",
                linespacing=0.98,
                color="#B42318",
                clip_on=False,
            )

    def style_event_ticks(ax, *, heatmap: bool = False) -> None:
        fontsize = 15.2 if heatmap else 16.2
        ax._scidata_tick_min = fontsize
        ax.tick_params(
            axis="both", which="major", direction="out", bottom=True, left=True,
            labelsize=fontsize, length=3.6 if heatmap else 5.0, width=1.35, pad=4,
        )
        for text in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
            text.set_fontfamily("Arial")
            text.set_fontweight("bold")

    def format_small_date(value: float, _pos: int) -> str:
        date = mdates.num2date(value)
        if (date.year, date.month) in {(2025, 5), (2026, 2)}:
            return date.strftime("%b ’%y")
        return date.strftime("%b")

    fig = plt.figure(figsize=(13.8, 10.2), facecolor=TOKENS["surface"])
    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=[2.15, 1.0],
        hspace=0.38,
        left=0.072,
        right=0.98,
        bottom=0.15,
        top=0.92,
    )
    small = outer[0, 0].subgridspec(2, 4, hspace=0.47, wspace=0.32)

    for idx, label in enumerate([park_type_label[t] for t in type_order]):
        ax = fig.add_subplot(small[idx // 4, idx % 4])
        sub = type_daily[type_daily["park_type_label"] == label].sort_values("date")
        color = type_colors[label]
        ax.plot(sub["date"], sub["daily_visits"] / 1_000_000, color=color, linewidth=0.55, alpha=0.45)
        ax.plot(sub["date"], sub["visits_7d"] / 1_000_000, color=color, linewidth=1.5)
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y1)
        add_focal_boxes(
            ax,
            pad_days=10,
            annotation_spacing_days=31,
            box_y0=0.07,
            box_height=0.82,
            annotation_y=0.96,
        )
        ax.set_ylabel("Visits (M)" if idx % 4 == 0 else "", fontsize=16.5, fontfamily="Arial")
        ax.set_facecolor("none")
        clean_axis(ax, grid_axis=None)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(1.35)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(2, 5, 8, 11)))
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(format_small_date))
        if idx // 4 == 1:
            plt.setp(ax.get_xticklabels(), rotation=32, ha="right", rotation_mode="anchor")
        else:
            ax.tick_params(axis="x", labelbottom=False)
        style_event_ticks(ax)
        if idx == 0:
            add_panel_label(ax, "a")
    blank_ax = fig.add_subplot(small[1, 3])
    blank_ax.axis("off")
    type_handles = [
        Line2D([0], [0], color=type_colors[label], linewidth=2.0, label=label)
        for label in [park_type_label[t] for t in type_order]
    ]
    blank_ax.legend(
        type_handles,
        [handle.get_label() for handle in type_handles],
        frameon=False,
        fontsize=15.2,
        ncol=1,
        loc="center left",
        title="Park type",
        title_fontsize=15.2,
        handlelength=1.55,
        labelspacing=0.34,
    )

    bottom = outer[1, 0].subgridspec(1, 3, width_ratios=[6.6, 1.8, 4.15], wspace=0)

    ax = fig.add_subplot(bottom[0, 0])
    for level in [level_label[l] for l in level_order if level_label[l] in set(level_daily["park_level_label"])]:
        sub = level_daily[level_daily["park_level_label"] == level]
        ax.plot(sub["date"], sub["visit_share_7d"], linewidth=1.35, label=level)
    add_focal_boxes(ax, box_y0=0.015, box_height=0.98)
    ax.set_ylabel("Share of daily visits", fontsize=16.5, fontfamily="Arial")
    ax.set_xlabel("")
    format_fraction_axis(ax, "y")
    format_date_axis(ax)
    ax.set_facecolor("none")
    clean_axis(ax, grid_axis=None)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1.35)
    style_event_ticks(ax)
    ax.legend(
        frameon=False,
        fontsize=14.4,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        title="Park level",
        title_fontsize=14.8,
        handlelength=1.55,
        labelspacing=0.42,
    )
    add_panel_label(ax, "b")

    ax = fig.add_subplot(bottom[0, 2])
    event_cmap = sns.diverging_palette(220, 45, s=70, l=60, as_cmap=True)
    event_cmap.set_bad(COLORS["neutral_xlight"])
    sns.heatmap(
        event_matrix_display,
        ax=ax,
        cmap=event_cmap,
        center=1,
        vmin=0.5,
        vmax=1.6,
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 14.0, "fontfamily": "Arial"},
        cbar=False,
    )
    for y, row in enumerate(event_matrix_display.index):
        for x, col in enumerate(event_matrix_display.columns):
            if pd.isna(event_matrix_display.loc[row, col]):
                ax.text(x + 0.5, y + 0.5, "n/a", ha="center", va="center", fontsize=5.8, color=TOKENS["muted"])
    ax.set_xlabel("")
    ax.set_ylabel("")
    heat_ylabels = ["Community", "Small garden", "Comprehensive", "Specialized", "Ecological", "Nature-like", "Historic"]
    ax.set_yticklabels(heat_ylabels[: len(event_matrix_display.index)], rotation=0)
    plt.setp(ax.get_xticklabels(), rotation=32, ha="right", rotation_mode="anchor")
    style_event_ticks(ax, heatmap=True)
    add_panel_label(ax, "c")

    fig.suptitle("Dynamic visitation, park-level shares and event-window summary", x=0.02, y=0.985, ha="left", fontsize=13, fontweight="bold")
    fig.text(
        0.02,
        0.018,
        "Daily flow totals and park-level shares are descriptive summaries of released records; event-window ratios use type-specific median daily visits as baseline.",
        ha="left",
        va="bottom",
        fontsize=8.4,
        color=TOKENS["muted"],
    )
    save_manuscript_plot(fig, "dynamic_visitation_active_edges")


def render_distance_patterns() -> None:
    park_type_label = {
        "社区公园": "Community",
        "游园": "Small garden",
        "综合公园": "Comprehensive",
        "专类公园": "Specialized",
        "生态公园": "Ecological",
        "自然（类）公园": "Nature-like",
        "历史名园": "Historic",
    }
    type_order = ["Community", "Small garden", "Comprehensive", "Specialized", "Ecological", "Nature-like", "Historic"]
    distance_bins = [-0.001, 1, 1.5, 3, 5, 10, 20, 40, np.inf]
    distance_labels = ["0-1", "1-1.5", "1.5-3", "3-5", "5-10", "10-20", "20-40", "40+"]
    distance_metrics = {
        "Euclidean straight-line": "euclidean_centroid_distance_km",
        "OSM network": "osm_network_distance_km",
    }

    od = pd.read_parquet(
        TABLES / "od_pair_aggregate_features.parquet",
        columns=["park_seq", "park_type", "total_flow", "euclidean_centroid_distance_km", "osm_network_distance_km"],
    )
    od = od.replace([np.inf, -np.inf], np.nan)
    od = od.dropna(subset=["total_flow", "euclidean_centroid_distance_km", "osm_network_distance_km"]).copy()
    od = od[
        (od["total_flow"] >= 0)
        & (od["euclidean_centroid_distance_km"] >= 0)
        & (od["osm_network_distance_km"] >= 0)
    ].copy()
    od["park_type_label"] = od["park_type"].map(park_type_label).fillna(od["park_type"].astype(str))
    od["route_ratio"] = od["osm_network_distance_km"] / od["euclidean_centroid_distance_km"].replace(0, np.nan)

    share_rows: list[pd.DataFrame] = []
    for metric_label, col in distance_metrics.items():
        temp = od[["total_flow", col]].copy()
        temp["distance_bin"] = pd.cut(temp[col], distance_bins, labels=distance_labels, include_lowest=True)
        summary = (
            temp.groupby("distance_bin", observed=False)
            .agg(total_flow=("total_flow", "sum"), od_pairs=("total_flow", "size"))
            .reset_index()
        )
        summary["distance_metric"] = metric_label
        summary["flow_share"] = summary["total_flow"] / summary["total_flow"].sum()
        summary["od_pair_share"] = summary["od_pairs"] / summary["od_pairs"].sum()
        summary["cum_flow_share"] = summary["flow_share"].cumsum()
        summary["cum_pair_share"] = summary["od_pair_share"].cumsum()
        share_rows.append(summary)
    distance_share = pd.concat(share_rows, ignore_index=True)
    distance_share.to_csv(MANUSCRIPT_TABLES / "final_fig06_osm_euclidean_distance_share_comparison.csv", index=False)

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
    for (metric_label, col), metric_group in [(item, od) for item in distance_metrics.items()]:
        for (park_seq, park_type_label), group in metric_group.groupby(["park_seq", "park_type_label"], observed=True):
            p50, p80, p90 = weighted_quantile(group[col].to_numpy(), group["total_flow"].to_numpy(), [0.5, 0.8, 0.9])
            service_rows.append(
                {
                    "distance_metric": metric_label,
                    "park_seq": park_seq,
                    "park_type_label": park_type_label,
                    "p50_km": p50,
                    "p80_km": p80,
                    "p90_km": p90,
                }
            )
    service = pd.DataFrame(service_rows)
    service_type = (
        service.groupby(["distance_metric", "park_type_label"], observed=True)[["p50_km", "p80_km", "p90_km"]]
        .median()
        .reset_index()
    )
    service_type["type_order"] = service_type["park_type_label"].map({name: i for i, name in enumerate(type_order)})
    service_type = service_type.sort_values(["type_order", "distance_metric"])
    service.to_csv(MANUSCRIPT_TABLES / "final_fig06_park_service_radius_distance_metric_comparison.csv", index=False)
    service_type.to_csv(MANUSCRIPT_TABLES / "final_fig06_service_radius_by_type_distance_metric_comparison.csv", index=False)

    overall_ratio = od["route_ratio"].replace([np.inf, -np.inf], np.nan).dropna().median()

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.4), facecolor=TOKENS["surface"])
    fig.subplots_adjust(left=0.10, right=0.987, bottom=0.10, top=0.958, hspace=0.46, wspace=0.47)
    legend_font = {"family": "Arial", "size": 14.0}

    def style_distance_axis(ax) -> None:
        ax.set_facecolor("none")
        clean_axis(ax, grid_axis=None)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(TOKENS["axis"])
            spine.set_linewidth(1.35)
        ax._scidata_tick_min = 16.2
        ax.tick_params(
            axis="both", which="major", direction="out", bottom=True, left=True,
            labelsize=16.2, length=5.0, width=1.35, pad=4,
        )
        for text in [*ax.get_xticklabels(), *ax.get_yticklabels(), ax.xaxis.label, ax.yaxis.label]:
            text.set_fontfamily("Arial")
            text.set_fontweight("bold")
        for label in (ax.xaxis.label, ax.yaxis.label):
            label.set_fontsize(16.5)

    ax = axes[0, 0]
    sample = od.sample(min(180_000, len(od)), random_state=202606)
    plot_sample = sample[
        sample["euclidean_centroid_distance_km"].le(80)
        & sample["osm_network_distance_km"].le(100)
    ].copy()
    hb = ax.hexbin(
        plot_sample["euclidean_centroid_distance_km"],
        plot_sample["osm_network_distance_km"],
        gridsize=48,
        cmap=sns.light_palette(COLORS["blue_mid"], as_cmap=True),
        mincnt=1,
        linewidths=0,
    )
    ax.plot([0, 80], [0, 80], color=COLORS["neutral_dark"], linestyle="--", linewidth=1.3, label="1:1 line")
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Euclidean straight-line distance (km)")
    ax.set_ylabel("OSM network distance (km)")
    style_distance_axis(ax)
    ax.legend(frameon=False, prop=legend_font, loc="upper left", handlelength=1.45, handletextpad=0.45)
    cbar = fig.colorbar(hb, ax=ax, fraction=0.050, pad=0.025)
    cbar.set_label("OD pairs", fontsize=15.0, fontfamily="Arial", fontweight="bold")
    cbar.outline.set_linewidth(1.35)
    cbar.ax._scidata_tick_min = 13.8
    cbar.ax.tick_params(labelsize=13.8, width=1.2, length=4.0, pad=3)
    for label in cbar.ax.get_yticklabels():
        label.set_fontfamily("Arial")
        label.set_fontweight("bold")
    ax.text(
        0.97, 0.05, f"Median ratio={overall_ratio:.2f}", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=13.8, fontfamily="Arial",
    )

    metric_styles = {
        "Euclidean straight-line": {"color": COLORS["neutral_mid"], "linestyle": "--", "marker": "s"},
        "OSM network": {"color": COLORS["blue_mid"], "linestyle": "-", "marker": "o"},
    }
    metric_linewidth = 1.95
    x = np.arange(len(distance_labels))

    ax = axes[0, 1]
    for metric_label in distance_metrics:
        sub = distance_share.loc[distance_share["distance_metric"].eq(metric_label)].copy()
        sub["distance_bin_label"] = sub["distance_bin"].astype(str)
        sub = sub.set_index("distance_bin_label").reindex(distance_labels)
        style = metric_styles[metric_label]
        ax.plot(
            x,
            sub["flow_share"],
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=4.3,
            linewidth=metric_linewidth,
            label=metric_label,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(distance_labels, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_xlabel("Distance bin (km)")
    ax.set_ylabel("Share of 400-day visits")
    format_fraction_axis(ax, "y")
    style_distance_axis(ax)
    ax.legend(frameon=False, prop=legend_font, loc="lower left", handlelength=1.45, handletextpad=0.45)

    ax = axes[1, 0]
    for metric_label in distance_metrics:
        sub = distance_share.loc[distance_share["distance_metric"].eq(metric_label)].copy()
        sub["distance_bin_label"] = sub["distance_bin"].astype(str)
        sub = sub.set_index("distance_bin_label").reindex(distance_labels)
        style = metric_styles[metric_label]
        ax.plot(
            x,
            sub["cum_flow_share"],
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=4.3,
            linewidth=metric_linewidth,
            label=metric_label,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(distance_labels, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_xlabel("Distance bin (km)")
    ax.set_ylabel("Cumulative share of visits")
    ax.set_ylim(0, 1.03)
    format_fraction_axis(ax, "y")
    style_distance_axis(ax)
    ax.legend(frameon=False, prop=legend_font, loc="lower right", handlelength=1.45, handletextpad=0.45)

    ax = axes[1, 1]
    p80 = (
        service_type.pivot(index="park_type_label", columns="distance_metric", values="p80_km")
        .reindex(type_order)
    )
    y = np.arange(len(p80))
    euclidean = p80["Euclidean straight-line"].to_numpy()
    osm = p80["OSM network"].to_numpy()
    ax.hlines(y, euclidean, osm, color=COLORS["neutral_light"], linewidth=2.0, zorder=1)
    ax.scatter(
        euclidean,
        y,
        s=38,
        marker="s",
        color=COLORS["neutral_mid"],
        edgecolor=COLORS["neutral_dark"],
        linewidth=0.45,
        label="Euclidean straight-line",
        zorder=3,
    )
    ax.scatter(
        osm,
        y,
        s=43,
        marker="o",
        color=COLORS["blue_mid"],
        edgecolor=COLORS["neutral_dark"],
        linewidth=0.45,
        label="OSM network",
        zorder=3,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(p80.index)
    ax.invert_yaxis()
    ax.set_xlabel("Median park-specific P80 distance (km)")
    ax.set_ylabel("")
    style_distance_axis(ax)
    ax.legend(frameon=False, prop=legend_font, loc="upper right", handlelength=1.45, handletextpad=0.45)

    fig.suptitle("OSM network distance consistency and descriptive distance ranges", x=0.02, y=0.985, ha="left", fontsize=13, fontweight="bold")
    fig.text(
        0.02,
        0.02,
        "Panel a is an internal consistency check; panels b-d describe reuse of the two distance fields and do not define planning service standards.",
        ha="left",
        va="bottom",
        fontsize=8.4,
        color=TOKENS["muted"],
    )
    save_manuscript_plot(fig, "distance_decay_service_radius")
