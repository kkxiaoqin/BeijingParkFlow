"""Match reported park visits to the observed flows and render the validation figure."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .paths import MANUSCRIPT_TABLES, TABLES
from .plotting import COLORS, TOKENS, add_panel_label, clean_axis, save_manuscript_plot


def build_official_comparison(official_path: Path, *, render: bool = True) -> None:
    if not official_path.exists():
        raise FileNotFoundError(official_path)

    daily = pd.read_parquet(TABLES / "daily_network_metrics.parquet")
    park_day = pd.read_parquet(TABLES / "park_daily_metrics.parquet")
    daily["date"] = pd.to_datetime(daily["date"])
    park_day["date"] = pd.to_datetime(park_day["date"])
    official = pd.read_csv(official_path) if official_path.suffix.lower() == ".csv" else pd.read_excel(official_path)
    official = official[["时间段", "具体时间段", "统计口径", "对象/公园", "数据", "来源", "来源网址"]].copy()
    official = official[official["数据"].notna() & official["来源网址"].notna()].copy()
    generic_objects = {"北京全市公园", "北京市属公园", "市属公园", "44家重点监测郊野公园"}
    park_name_map = {
        "天坛公园": ["天坛公园"],
        "颐和园": ["颐和园"],
        "圆明园": ["圆明园遗址公园"],
        "圆明园遗址公园": ["圆明园遗址公园"],
        "朝阳公园": ["朝阳公园"],
        "地坛公园": ["地坛公园"],
    }
    level_label = {
        "citywide_all_parks": "Citywide parks",
        "municipal_parks": "Municipal parks",
        "single_park": "Single parks",
        "country_parks_44": "44 monitored country parks",
    }
    status_label = {
        "matched_full_window": "Matched",
        "outside_dataset_window": "Outside OD window",
        "unsupported_level": "Unsupported level",
        "no_park_match": "No park match",
    }
    event_label_map = {
        "2025年五一": "2025 May Day",
        "2025年端午": "2025 Dragon Boat",
        "2025年国庆中秋连休": "2025 National Day",
        "2025年国庆中秋单日": "2025 Oct 8",
        "2026年春节": "2026 Spring Festival",
        "2026年春节首日": "2026 Spring day 1",
        "2026年五一": "2026 May Day",
    }

    def parse_level(row: pd.Series) -> str:
        scope = str(row["统计口径"])
        obj = str(row["对象/公园"])
        if "全市" in scope:
            return "citywide_all_parks"
        if "市属" in scope or "市属" in obj:
            return "municipal_parks"
        if "重点监测郊野" in scope or "郊野" in obj:
            return "country_parks_44"
        if obj not in generic_objects and obj != "nan":
            return "single_park"
        return "note_or_other"

    def parse_official_count(row: pd.Series) -> float:
        text = str(row["数据"]).strip().replace(",", "")
        match = re.search(r"([0-9]+(?:\.[0-9]+)?)", text)
        if not match:
            return np.nan
        value = float(match.group(1))
        if "亿" in text:
            value *= 1e8
        elif "万" in text:
            value *= 1e4
        elif row["validation_level"] == "single_park" and value < 10000:
            value *= 1e4
        return value

    def inferred_10k_unit(row: pd.Series) -> bool:
        text = str(row["数据"]).strip().replace(",", "")
        match = re.search(r"([0-9]+(?:\.[0-9]+)?)", text)
        return bool(
            match
            and row["validation_level"] == "single_park"
            and "万" not in text
            and "亿" not in text
            and float(match.group(1)) < 10000
        )

    def parse_date_window(text: object) -> tuple[pd.Timestamp, pd.Timestamp]:
        dates = re.findall(r"(20\d{2}-\d{2}-\d{2})", str(text))
        if not dates:
            return pd.NaT, pd.NaT
        return pd.Timestamp(dates[0]), pd.Timestamp(dates[-1])

    official["validation_level"] = official.apply(parse_level, axis=1)
    official["count_unit_inferred_10k"] = official.apply(inferred_10k_unit, axis=1)
    official["official_visits"] = official.apply(parse_official_count, axis=1)
    official[["start_date", "end_date"]] = official["具体时间段"].apply(lambda text: pd.Series(parse_date_window(text)))
    official["days"] = (official["end_date"] - official["start_date"]).dt.days + 1
    official = official.drop_duplicates(
        subset=["validation_level", "对象/公园", "start_date", "end_date", "official_visits", "来源网址"]
    ).copy()
    official["period_family"] = np.select(
        [official["时间段"].astype(str).str.contains("全年"), official["days"].eq(1)],
        ["annual", "single_day"],
        default="holiday_window",
    )
    official["event_label"] = official["时间段"].map(event_label_map).fillna(official["时间段"].astype(str))
    official["level_label"] = official["validation_level"].map(level_label).fillna("Other")

    validation_rows = []
    for _, row in official.iterrows():
        start, end = row["start_date"], row["end_date"]
        full_cover = pd.notna(start) and pd.notna(end) and start >= daily["date"].min() and end <= daily["date"].max()
        record = row.to_dict()
        if not full_cover:
            record.update(match_status="outside_dataset_window", matched_od_scope="outside OD date range", od_visits=np.nan, coverage_days=0, od_to_official=np.nan)
            validation_rows.append(record)
            continue

        date_mask = park_day["date"].between(start, end)
        if row["validation_level"] == "citywide_all_parks":
            od_visits = float(daily.loc[daily["date"].between(start, end), "total_flow"].sum())
            match_status = "matched_full_window"
            matched_scope = "citywide 829 filtered parks"
        elif row["validation_level"] == "municipal_parks":
            od_visits = float(park_day.loc[date_mask & park_day["district"].eq("市公园管理中心"), "park_daily_total_flow"].sum())
            match_status = "matched_full_window"
            matched_scope = "district == 市公园管理中心"
        elif row["validation_level"] == "single_park":
            names = park_name_map.get(str(row["对象/公园"]), [str(row["对象/公园"])])
            sub = park_day[date_mask & park_day["park_name"].isin(names)]
            od_visits = float(sub["park_daily_total_flow"].sum()) if not sub.empty else np.nan
            match_status = "matched_full_window" if not sub.empty else "no_park_match"
            matched_scope = ";".join(names) if not sub.empty else "no park match"
        else:
            od_visits = np.nan
            match_status = "unsupported_level"
            matched_scope = "not comparable level"

        coverage_days = daily.loc[daily["date"].between(start, end), "date"].nunique()
        record.update(
            match_status=match_status,
            matched_od_scope=matched_scope,
            od_visits=od_visits,
            coverage_days=coverage_days,
            od_to_official=od_visits / row["official_visits"] if pd.notna(od_visits) and row["official_visits"] else np.nan,
        )
        validation_rows.append(record)

    validation = pd.DataFrame(validation_rows)
    matched = validation[
        validation["match_status"].eq("matched_full_window")
        & validation["official_visits"].notna()
        & validation["od_visits"].notna()
    ].copy()
    matched["official_index_within_level"] = np.nan
    matched["od_index_within_level"] = np.nan
    for _, group in matched.groupby(["validation_level", "period_family"], observed=True):
        idx = group.index
        matched.loc[idx, "official_index_within_level"] = group["official_visits"] / group["official_visits"].mean()
        matched.loc[idx, "od_index_within_level"] = group["od_visits"] / group["od_visits"].mean()

    matched["level_median_penetration"] = np.nan
    matched["calibrated_official_visits"] = np.nan
    matched["abs_pct_error_after_level_calibration"] = np.nan
    for _, group in matched.groupby("validation_level", observed=True):
        idx = group.index
        penetration = group["od_to_official"].median()
        matched.loc[idx, "level_median_penetration"] = penetration
        matched.loc[idx, "calibrated_official_visits"] = group["official_visits"] * penetration
        matched.loc[idx, "abs_pct_error_after_level_calibration"] = (
            matched.loc[idx, "od_visits"] - matched.loc[idx, "calibrated_official_visits"]
        ).abs() / matched.loc[idx, "calibrated_official_visits"]

    matched["selected_validation_group"] = np.select(
        [
            matched["validation_level"].eq("citywide_all_parks") & matched["period_family"].eq("holiday_window"),
            matched["validation_level"].eq("municipal_parks") & matched["period_family"].eq("holiday_window"),
            matched["validation_level"].eq("single_park") & matched["对象/公园"].isin(["天坛公园", "圆明园", "颐和园"]),
        ],
        ["Citywide holidays", "Municipal holidays", matched["对象/公园"].astype(str)],
        default="Not selected",
    )
    matched["group_median_penetration"] = np.nan
    matched["group_calibrated_official_visits"] = np.nan
    matched["abs_pct_error_after_group_calibration"] = np.nan
    for _, group in matched[matched["selected_validation_group"].ne("Not selected")].groupby("selected_validation_group", observed=True):
        idx = group.index
        penetration = group["od_to_official"].median()
        matched.loc[idx, "group_median_penetration"] = penetration
        matched.loc[idx, "group_calibrated_official_visits"] = group["official_visits"] * penetration
        matched.loc[idx, "abs_pct_error_after_group_calibration"] = (
            matched.loc[idx, "od_visits"] - matched.loc[idx, "group_calibrated_official_visits"]
        ).abs() / matched.loc[idx, "group_calibrated_official_visits"]

    for col in matched.columns:
        if col not in validation.columns:
            validation[col] = np.nan
    validation.update(matched)
    validation["match_status_label"] = validation["match_status"].map(status_label).fillna(validation["match_status"])

    summary_rows = []
    for (level, family), group in matched.groupby(["validation_level", "period_family"], observed=True):
        record = {
            "validation_level": level,
            "level_label": level_label.get(level, level),
            "period_family": family,
            "records": len(group),
            "median_penetration": group["od_to_official"].median(),
            "penetration_iqr": group["od_to_official"].quantile(0.75) - group["od_to_official"].quantile(0.25),
            "median_abs_pct_error_after_level_calibration": group["abs_pct_error_after_level_calibration"].median(),
        }
        if len(group) >= 2:
            record["spearman_trend"] = group["official_visits"].rank(method="average").corr(group["od_visits"].rank(method="average"))
            record["pearson_index"] = group["official_index_within_level"].corr(group["od_index_within_level"])
        summary_rows.append(record)
    level_summary = pd.DataFrame(summary_rows)

    selected = matched[matched["selected_validation_group"].ne("Not selected")].copy()
    selected_summary_rows = []
    for group_name, group in selected.groupby("selected_validation_group", observed=True):
        record = {
            "selected_validation_group": group_name,
            "records": len(group),
            "median_penetration": group["od_to_official"].median(),
            "penetration_iqr": group["od_to_official"].quantile(0.75) - group["od_to_official"].quantile(0.25),
            "median_abs_pct_error_after_group_calibration": group["abs_pct_error_after_group_calibration"].median(),
        }
        if len(group) >= 2:
            record["spearman_trend"] = group["official_visits"].rank(method="average").corr(group["od_visits"].rank(method="average"))
            record["pearson_index"] = (group["official_visits"] / group["official_visits"].mean()).corr(group["od_visits"] / group["od_visits"].mean())
        selected_summary_rows.append(record)
    selected_summary = pd.DataFrame(selected_summary_rows)

    layer_counts = (
        validation.groupby(["level_label", "match_status_label"], observed=True)
        .size()
        .reset_index(name="records")
    )
    validation.to_csv(MANUSCRIPT_TABLES / "final_fig05_official_validation_all_records.csv", index=False)
    layer_counts.to_csv(MANUSCRIPT_TABLES / "final_fig05_official_validation_source_layers.csv", index=False)
    level_summary.to_csv(MANUSCRIPT_TABLES / "final_fig05_official_validation_level_summary.csv", index=False)
    selected.to_csv(MANUSCRIPT_TABLES / "final_fig05_official_validation_selected_records.csv", index=False)
    selected_summary.to_csv(MANUSCRIPT_TABLES / "final_fig05_official_validation_selected_summary.csv", index=False)
    if not render:
        return

    city = selected[selected["selected_validation_group"].eq("Citywide holidays")].sort_values("start_date")
    muni = selected[selected["selected_validation_group"].eq("Municipal holidays")].sort_values("start_date")
    single = selected[selected["selected_validation_group"].isin(["天坛公园", "圆明园", "颐和园"])].copy()
    single["single_official_index"] = single.groupby("selected_validation_group", observed=True)["official_visits"].transform(lambda s: s / s.mean())
    single["single_od_index"] = single.groupby("selected_validation_group", observed=True)["od_visits"].transform(lambda s: s / s.mean())

    fig = plt.figure(figsize=(15.0, 6.8), facecolor=TOKENS["surface"])
    gs = fig.add_gridspec(1, 3, wspace=0.42, bottom=0.42, top=0.945, left=0.073, right=0.98)
    legend_font = {"family": "Arial", "size": 14.4}
    legend_title_font = {"family": "Arial", "size": 15.0}

    def style_validation_axis(ax, panel: str) -> None:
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
        if panel in {"a", "b"}:
            ax._scidata_xtick_min = 14.0
            ax.tick_params(axis="x", labelsize=ax._scidata_xtick_min)
        for text in [*ax.get_xticklabels(), *ax.get_yticklabels(), ax.xaxis.label, ax.yaxis.label]:
            text.set_fontfamily("Arial")
            text.set_fontweight("bold")
        for text in (ax.xaxis.label, ax.yaxis.label):
            text.set_fontsize(16.5)
        add_panel_label(ax, panel)

    def holiday_tick(event: str) -> str:
        year, _, name = event.partition(" ")
        return "\n".join([year, name]) if name == "May Day" else "\n".join(event.split())

    def plot_index_panel(
        ax,
        frame: pd.DataFrame,
        label: str,
        color: str,
        y_label: str,
    ) -> None:
        x = np.arange(len(frame))
        ax.plot(x, frame["official_index_within_level"], marker="o", markersize=5.3, color=COLORS["neutral_dark"], linewidth=1.85, label="Official statistics")
        ax.plot(x, frame["od_index_within_level"], marker="o", markersize=5.3, color=color, linestyle="--", linewidth=1.95, label="OD-based visitation")
        ax.set_xticks(x)
        ax.set_xticklabels([holiday_tick(str(event)) for event in frame["event_label"]])
        ax.set_ylabel(y_label)
        ax.set_ylim(0.3, 1.6)
        ax.set_yticks([0.4, 0.7, 1.0, 1.3, 1.6])
        ax.legend(
            frameon=False, prop=legend_font, loc="lower right", bbox_to_anchor=(1.0, 0.04),
            handlelength=1.45, handletextpad=0.55,
        )
        spearman = frame["official_visits"].rank(method="average").corr(frame["od_visits"].rank(method="average"))
        ax.text(
            0.97, 0.92, f"Spearman r={spearman:.2f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=14.4, fontfamily="Arial",
        )
        style_validation_axis(ax, label)

    plot_index_panel(
        ax=fig.add_subplot(gs[0, 0]),
        frame=city,
        label="a",
        color=COLORS["blue_mid"],
        y_label="Citywide relative visitation\n(1.0 = average of holidays shown)",
    )
    plot_index_panel(
        ax=fig.add_subplot(gs[0, 1]),
        frame=muni,
        label="b",
        color=COLORS["olive_mid"],
        y_label="Municipal-park relative visitation\n(1.0 = average of holidays shown)",
    )

    park_specs = [
        ("天坛公园", "Tiantan Park", COLORS["gold_base"]),
        ("圆明园", "Yuanmingyuan", COLORS["orange_base"]),
        ("颐和园", "Summer Palace", COLORS["pink_base"]),
    ]
    event_markers = {
        "2025 May Day": "o",
        "2025 National Day": "s",
        "2026 Spring Festival": "^",
        "2026 May Day": "D",
    }
    event_labels = {
        "2025 May Day": "2025 May Day",
        "2025 National Day": "2025 National Day",
        "2026 Spring Festival": "2026 Spring Festival",
        "2026 May Day": "2026 May Day",
    }
    ax = fig.add_subplot(gs[0, 2])
    plot_min, plot_max = 0.35, 1.65
    band_x = np.linspace(plot_min, plot_max, 300)
    ax.fill_between(
        band_x,
        np.maximum(plot_min, 0.8 * band_x),
        np.minimum(plot_max, 1.2 * band_x),
        color=COLORS["blue_xlight"],
        alpha=0.72,
        linewidth=0,
        zorder=0,
    )
    ax.fill_between(
        band_x,
        np.maximum(plot_min, 0.9 * band_x),
        np.minimum(plot_max, 1.1 * band_x),
        color=COLORS["blue_light"],
        alpha=0.78,
        linewidth=0,
        zorder=1,
    )
    for group_name, park_label, color in park_specs:
        group = single[single["selected_validation_group"].eq(group_name)].sort_values("start_date")
        for _, row in group.iterrows():
            ax.scatter(
                row["single_official_index"],
                row["single_od_index"],
                s=55,
                marker=event_markers[row["event_label"]],
                color=color,
                edgecolor=COLORS["neutral_dark"],
                linewidth=0.55,
                zorder=3,
            )
    common_relative_ticks = [0.4, 0.7, 1.0, 1.3, 1.6]
    ax.plot([plot_min, plot_max], [plot_min, plot_max], color=COLORS["neutral_dark"], linestyle="--", linewidth=0.9)
    ax.set_xlim(plot_min, plot_max)
    ax.set_ylim(plot_min, plot_max)
    ax.set_xticks(common_relative_ticks)
    ax.set_yticks(common_relative_ticks)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Official relative holiday visitation\n(each park mean = 1)")
    ax.set_ylabel("OD-based relative holiday visitation\n(each park mean = 1)")
    park_handles = [
        Line2D([], [], marker="o", linestyle="None", markerfacecolor=color, markeredgecolor=COLORS["neutral_dark"], markersize=7, label=park_label)
        for _, park_label, color in park_specs
    ]
    event_handles = [
        Line2D([], [], marker=marker, linestyle="None", color=COLORS["neutral_dark"], markersize=6, label=event_labels[event_name])
        for event_name, marker in event_markers.items()
    ]
    park_legend = ax.legend(
        handles=park_handles, title="Park", frameon=False, prop=legend_font,
        title_fontproperties=legend_title_font, loc="upper left", handlelength=1.0, handletextpad=0.45,
    )
    ax.add_artist(park_legend)
    agreement_handles = [
        Patch(facecolor=COLORS["blue_light"], edgecolor="none", alpha=0.78, label="±10%"),
        Patch(facecolor=COLORS["blue_xlight"], edgecolor="none", alpha=0.72, label="±20%"),
    ]
    inset_legend_font = {"family": "Arial", "size": 13.0}
    inset_title_font = {"family": "Arial", "size": 13.5}
    agreement_legend = ax.legend(
        handles=agreement_handles, title="Agreement", frameon=False, prop=inset_legend_font,
        title_fontproperties=inset_title_font, loc="lower left", bbox_to_anchor=(0.0, 0.34),
        handlelength=1.0, handletextpad=0.45, labelspacing=0.28,
    )
    ax.add_artist(agreement_legend)
    ax.legend(
        handles=event_handles, title="Holiday window", frameon=False, prop=inset_legend_font,
        title_fontproperties=inset_title_font, loc="lower right",
        handlelength=0.9, handletextpad=0.45, labelspacing=0.32,
    )
    style_validation_axis(ax, "c")

    city_summary = selected_summary.loc[selected_summary["selected_validation_group"].eq("Citywide holidays")].iloc[0]
    muni_summary = selected_summary.loc[selected_summary["selected_validation_group"].eq("Municipal holidays")].iloc[0]
    save_manuscript_plot(fig, "official_validation")
