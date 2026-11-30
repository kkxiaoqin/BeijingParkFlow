"""Specify, fit and audit the seeded origin–destination flow model."""

from __future__ import annotations

import textwrap
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from .paths import MANUSCRIPT_TABLES, SCHEMA, TABLES
from .plotting import COLORS, TOKENS, clean_axis, save_manuscript_plot


# Feature contract and model settings

MODEL_SPEC_ID = "osm_selected_attributes_v3_no_density_cell_sum"


TARGET_FLOW = "total_flow"


MODEL_SEEDS = (202601, 202602, 202603, 202604, 202605)


PAIR_SAMPLE_SIZE = 45_000


TEST_FRACTION = 0.22


INTERACTION_FEATURES = (
    "osm_network_distance_km",
    "osm_network_type",
)


ORIGIN_FEATURES = (
    "unit_pop_total",
    "unit_pop_density_persons_per_ha_mean",
    "unit_age0_14_ratio",
    "unit_age65above_ratio",
    "unit_total_poi_count",
    "unit_bus_stations_count",
    "unit_metro_stations_count",
    "house_price_2025_equivalent",
    "house_price_spatial_rank_fused",
)


DESTINATION_FEATURES = (
    "park_type",
    "park_level",
    "park_area_km2_calc",
    "park_poi_inside_total_count",
    "park_poi_500m_total_count",
    "park_bus_stations_500m",
    "park_metro_stations_500m",
    "park_house_price_mean",
)


NUMERIC_FEATURES = (
    "osm_network_distance_km",
    "unit_pop_total",
    "unit_pop_density_persons_per_ha_mean",
    "unit_age0_14_ratio",
    "unit_age65above_ratio",
    "unit_total_poi_count",
    "unit_bus_stations_count",
    "unit_metro_stations_count",
    "house_price_2025_equivalent",
    "house_price_spatial_rank_fused",
    "park_area_km2_calc",
    "park_poi_inside_total_count",
    "park_poi_500m_total_count",
    "park_bus_stations_500m",
    "park_metro_stations_500m",
    "park_house_price_mean",
)


CATEGORICAL_FEATURES = (
    "park_type",
    "park_level",
    "osm_network_type",
)


ALL_FEATURES = INTERACTION_FEATURES + ORIGIN_FEATURES + DESTINATION_FEATURES


FEATURE_LABELS = {
    "osm_network_distance_km": "OSM network distance",
    "osm_network_type": "OSM network type",
    "unit_pop_total": "Origin population",
    "unit_pop_density_persons_per_ha_mean": "Origin pop. density",
    "unit_age0_14_ratio": "Child resident share",
    "unit_age65above_ratio": "Older resident share",
    "unit_total_poi_count": "Origin POI count",
    "unit_bus_stations_count": "Origin bus-related POIs",
    "unit_metro_stations_count": "Origin metro/rail-related POIs",
    "house_price_2025_equivalent": "Origin housing price",
    "house_price_spatial_rank_fused": "Origin price rank",
    "park_area_km2_calc": "Park area",
    "park_poi_inside_total_count": "POIs inside park",
    "park_poi_500m_total_count": "POIs near park",
    "park_bus_stations_500m": "Bus-related POIs near park",
    "park_metro_stations_500m": "Metro/rail-related POIs near park",
    "park_house_price_mean": "Nearby housing price",
    "park_type": "Park type",
    "park_level": "Park level",
}


def feature_blocks() -> dict[str, list[str]]:
    return {
        "OSM distance only": ["osm_network_distance_km"],
        "Origin": list(ORIGIN_FEATURES),
        "Destination": list(DESTINATION_FEATURES),
        "Origin + destination": list(ORIGIN_FEATURES + DESTINATION_FEATURES),
        "All selected": list(ALL_FEATURES),
    }


def prepare_feature_matrix(data: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    matrix = data.loc[:, list(features)].copy()
    numeric = set(NUMERIC_FEATURES)
    categorical = set(CATEGORICAL_FEATURES)
    for feature in features:
        if feature in numeric:
            matrix[feature] = pd.to_numeric(matrix[feature], errors="coerce").astype("float32")
        elif feature in categorical:
            matrix[feature] = matrix[feature].astype("category").cat.codes.replace(-1, np.nan).astype("float32")
        else:
            raise KeyError(f"Unknown Fig. 8 feature: {feature}")
    return matrix


def make_xgb_regressor(seed: int) -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        n_estimators=80,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.86,
        colsample_bytree=0.86,
        min_child_weight=10,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=8,
        eval_metric="rmse",
    )


def feature_specification() -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for group, features in {
        "Interaction": INTERACTION_FEATURES,
        "Origin": ORIGIN_FEATURES,
        "Destination": DESTINATION_FEATURES,
    }.items():
        for feature in features:
            rows.append(
                {
                    "feature_set": MODEL_SPEC_ID,
                    "feature_group": group,
                    "feature": feature,
                    "feature_label": FEATURE_LABELS[feature],
                    "data_type": "categorical" if feature in CATEGORICAL_FEATURES else "numeric",
                }
            )
    return pd.DataFrame(rows)


# Training and feature-block comparisons

DIST_BINS = [0, 1, 1.5, 3, 5, 10, 20, 40, np.inf]


DIST_LABELS = ["0-1", "1-1.5", "1.5-3", "3-5", "5-10", "10-20", "20-40", "40+"]


def common_part_of_commuters(observed: pd.Series | np.ndarray, predicted: pd.Series | np.ndarray) -> float:
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mask = np.isfinite(observed) & np.isfinite(predicted) & (observed >= 0) & (predicted >= 0)
    if not mask.any():
        return np.nan
    denom = observed[mask].sum() + predicted[mask].sum()
    if denom <= 0:
        return np.nan
    return float(2.0 * np.minimum(observed[mask], predicted[mask]).sum() / denom)


def read_model_inputs() -> pd.DataFrame:
    columns = [TARGET_FLOW, *ALL_FEATURES]
    pairs = pd.read_parquet(TABLES / "od_pair_aggregate_features.parquet", columns=columns)
    pairs = pairs.replace([np.inf, -np.inf], np.nan)
    return pairs.loc[pairs[TARGET_FLOW].notna() & pairs[TARGET_FLOW].ge(0)].copy()


def fit_model_samples(od: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    features = list(ALL_FEATURES)

    metrics_rows: list[dict[str, float]] = []
    importance_rows: list[dict[str, float | str | int]] = []
    holdout_rows: list[pd.DataFrame] = []
    sample_n = min(PAIR_SAMPLE_SIZE, len(od))
    for seed in MODEL_SEEDS:
        sample = od.sample(sample_n, random_state=seed).copy()
        X = prepare_feature_matrix(sample, features)
        y_log = np.log1p(sample[TARGET_FLOW]).astype("float32")
        train_idx, test_idx = train_test_split(sample.index, test_size=TEST_FRACTION, random_state=seed)
        X_train = X.loc[train_idx]
        X_test = X.loc[test_idx]
        y_train = y_log.loc[train_idx]
        y_test_log = y_log.loc[test_idx]
        model = make_xgb_regressor(seed)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test_log)], verbose=False)
        booster = model.get_booster()
        gain = booster.get_score(importance_type="gain")
        weight = booster.get_score(importance_type="weight")
        for feature in features:
            importance_rows.append(
                {
                    "seed": seed,
                    "feature": feature,
                    "feature_label": FEATURE_LABELS.get(feature, feature),
                    "gain_importance_seed": float(gain.get(feature, 0.0)),
                    "split_importance_seed": float(weight.get(feature, 0.0)),
                }
            )
        pred_log = model.predict(X_test)
        test = sample.loc[test_idx].copy()
        observed = test["total_flow"].to_numpy(dtype=float)
        predicted = np.maximum(0, np.expm1(pred_log))
        total_scale = observed.sum() / predicted.sum() if predicted.sum() > 0 else np.nan
        predicted_calibrated = predicted * total_scale
        metrics_rows.append(
            {
                "seed": seed,
                "feature_set": MODEL_SPEC_ID,
                "sample_rows": len(sample),
                "train_rows": len(train_idx),
                "test_rows": len(test),
                "model": "XGBRegressor_hist",
                "n_estimators": int(model.n_estimators),
                "r2_log1p": r2_score(y_test_log, pred_log),
                "mae_flow": mean_absolute_error(observed, predicted_calibrated),
                "cpc_raw": common_part_of_commuters(observed, predicted),
                "cpc_total_calibrated": common_part_of_commuters(observed, predicted_calibrated),
                "prediction_total_scale": total_scale,
            }
        )
        keep = test[["total_flow", "osm_network_distance_km"]].copy()
        keep["predicted_flow_calibrated"] = predicted_calibrated
        holdout_rows.append(keep)

    metrics = pd.DataFrame(metrics_rows)
    importance_seed = pd.DataFrame(importance_rows)
    importance_seed.insert(0, "feature_set", MODEL_SPEC_ID)
    importance_seed.to_csv(MANUSCRIPT_TABLES / "fig08_gain_by_seed_and_feature.csv", index=False)
    feature_order = pd.DataFrame({"feature": features, "feature_order": np.arange(len(features))})
    importance = (
        importance_seed.groupby(["feature", "feature_label"], as_index=False)
        .agg(
            gain_importance=("gain_importance_seed", "mean"),
            split_importance=("split_importance_seed", "mean"),
            nonzero_seed_count=("gain_importance_seed", lambda s: int((s > 0).sum())),
        )
        .merge(feature_order, on="feature", how="right")
        .sort_values("gain_importance", ascending=False)
    )
    importance["feature_set"] = MODEL_SPEC_ID
    importance["feature_label"] = importance["feature_label"].fillna(importance["feature"].map(FEATURE_LABELS)).fillna(importance["feature"])
    holdout = pd.concat(holdout_rows, ignore_index=True)
    holdout["distance_bin"] = pd.cut(holdout["osm_network_distance_km"], DIST_BINS, labels=DIST_LABELS, include_lowest=True)
    distance_fit = (
        holdout.groupby("distance_bin", observed=False)
        .agg(observed_mean=("total_flow", "mean"), predicted_mean=("predicted_flow_calibrated", "mean"), records=("total_flow", "size"))
        .reset_index()
    )
    distance_fit.insert(0, "feature_set", MODEL_SPEC_ID)
    return metrics, importance, distance_fit


def _cpc_calibrated(observed: np.ndarray, predicted: np.ndarray) -> float:
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    predicted = np.clip(predicted, 0, None)
    scale = observed.sum() / predicted.sum() if predicted.sum() > 0 else 1.0
    calibrated = predicted * scale
    denom = observed.sum() + calibrated.sum()
    return float(2 * np.minimum(observed, calibrated).sum() / denom) if denom > 0 else np.nan


def fit_feature_ablation(data: pd.DataFrame) -> pd.DataFrame:
    blocks = feature_blocks()
    rows = []
    for seed in MODEL_SEEDS:
        sample = data.sample(n=min(PAIR_SAMPLE_SIZE, len(data)), random_state=seed).copy()
        y = np.log1p(sample[TARGET_FLOW].clip(lower=0).to_numpy())
        train_idx, test_idx = train_test_split(sample.index, test_size=TEST_FRACTION, random_state=seed)
        for block_order, (block_name, features) in enumerate(blocks.items()):
            X = prepare_feature_matrix(sample, features)
            X_train, X_test = X.loc[train_idx], X.loc[test_idx]
            y_train, y_test = y[X.index.get_indexer(train_idx)], y[X.index.get_indexer(test_idx)]
            obs_test = sample.loc[test_idx, TARGET_FLOW].clip(lower=0).to_numpy()
            model = make_xgb_regressor(seed)
            model.fit(X_train, y_train)
            pred_log = model.predict(X_test)
            pred_flow = np.expm1(pred_log)
            rows.append(
                {
                    "seed": seed,
                    "feature_set": MODEL_SPEC_ID,
                    "feature_block": block_name,
                    "block_order": block_order,
                    "test_rows": len(y_test),
                    "n_features": X.shape[1],
                    "r2_log1p": r2_score(y_test, pred_log),
                    "mae_flow": mean_absolute_error(obs_test, np.clip(pred_flow, 0, None)),
                    "cpc_total_calibrated": _cpc_calibrated(obs_test, pred_flow),
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(MANUSCRIPT_TABLES / "final_fig08_feature_block_ablation.csv", index=False)
    return result


def write_model_feature_audit(output: Path):
    specification = feature_specification()
    crosswalk = pd.read_csv(SCHEMA / "field_crosswalk.csv").dropna(subset=["released_field"])
    mapped = crosswalk.drop_duplicates("current_field").set_index("current_field")["released_field"].to_dict()
    derived = {
        "unit_pop_density_persons_per_ha_mean": (
            "supplement: unit_pop_density_persons_per_ha_mean", "Original ASPECT density raster zonal mean; not population divided by area"
        ),
        "unit_age0_14_ratio": ("unit_population_age_0_14; unit_population", "Divide age-group count by positive total population"),
        "unit_age65above_ratio": ("unit_population_age_65_plus; unit_population", "Divide age-group count by positive total population"),
        "park_area_km2_calc": ("park_area_m2", "Divide square metres by 1,000,000"),
    }
    rows = []
    for feature in specification["feature"]:
        rows.append(derived[feature] if feature in derived else (
            mapped[feature], "Use published value; apply the recorded categorical encoding for categorical features"
        ))
    specification[["published_field_or_input", "reconstruction"]] = pd.DataFrame(rows, index=specification.index)
    specification.to_csv(output / "fig08c_feature_mapping_audit.csv", index=False)


# Publication plots

def render_model_diagnostics(
    metrics: pd.DataFrame,
    feature_importance: pd.DataFrame,
    dist_fit: pd.DataFrame,
    ablation: pd.DataFrame,
) -> None:
    def feature_group(feature_name: str) -> str:
        if feature_name in ORIGIN_FEATURES:
            return "Origin"
        if feature_name in DESTINATION_FEATURES:
            return "Destination"
        return "Interaction"

    top20 = feature_importance.sort_values("gain_importance", ascending=False).head(20).copy()
    top20["odi_group"] = top20["feature"].map(feature_group)
    top20["gain_share_top20"] = top20["gain_importance"] / top20["gain_importance"].sum()
    group_order = ["Origin", "Destination", "Interaction"]
    group_share = (
        top20.groupby("odi_group", observed=True)["gain_importance"]
        .sum()
        .reindex(group_order)
        .rename("gain_importance")
        .reset_index()
    )
    group_share["gain_share"] = group_share["gain_importance"] / group_share["gain_importance"].sum()
    group_share["feature_set"] = MODEL_SPEC_ID
    top20.to_csv(MANUSCRIPT_TABLES / "final_fig08_top20_feature_importance.csv", index=False)
    group_share.to_csv(MANUSCRIPT_TABLES / "final_fig08_feature_group_gain_share.csv", index=False)
    dist_fit.to_csv(MANUSCRIPT_TABLES / "final_fig08_distance_bin_prediction_profile.csv", index=False)
    metrics.to_csv(MANUSCRIPT_TABLES / "final_fig08_model_metrics.csv", index=False)
    feature_specification().to_csv(MANUSCRIPT_TABLES / "final_fig08_model_feature_specification.csv", index=False)

    fig = plt.figure(figsize=(14.5, 9.4), facecolor=TOKENS["surface"])
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.0, 1.28],
        hspace=0.44,
        wspace=0.62,
        left=0.17,
        right=0.985,
        bottom=0.10,
        top=0.95,
    )

    def style_model_axis(ax, label: str) -> None:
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
        if label == "b":
            ax._scidata_xtick_min = 14.5
            ax.tick_params(axis="x", labelsize=ax._scidata_xtick_min)
        elif label == "c":
            ax._scidata_ytick_min = 14.2
            ax.tick_params(axis="y", labelsize=ax._scidata_ytick_min, length=3.8)
        for text in [*ax.get_xticklabels(), *ax.get_yticklabels(), ax.xaxis.label, ax.yaxis.label]:
            text.set_fontfamily("Arial")
            text.set_fontweight("bold")
        for text in (ax.xaxis.label, ax.yaxis.label):
            text.set_fontsize(16.5)
        ax.annotate(
            label, xy=(-0.10, 1.0), xycoords="axes fraction", xytext=(0, 5),
            textcoords="offset points", ha="left", va="bottom", annotation_clip=False,
            fontsize=16.0, fontweight="bold", fontfamily="Arial", color=TOKENS["ink"],
        )

    ax = fig.add_subplot(gs[0, 0])
    block_order = ablation.sort_values("block_order")["feature_block"].drop_duplicates().tolist()
    y = np.arange(len(block_order))
    rng = np.random.default_rng(202608)
    for idx, block in enumerate(block_order):
        values = ablation.loc[ablation["feature_block"].eq(block), "r2_log1p"].to_numpy()
        ax.scatter(values, np.full(len(values), idx) + rng.normal(0, 0.022, len(values)), s=38, color=COLORS["blue_mid"], alpha=0.72, linewidth=0)
        ax.scatter(values.mean(), idx, s=104, facecolor="none", edgecolor=COLORS["blue_dark"], linewidth=1.45, zorder=4)
    ax.set_yticks(y)
    block_tick_labels = {
        "OSM distance only": "OSM distance\nonly",
        "Origin + destination": "Origin +\ndestination",
    }
    ax.set_yticklabels([block_tick_labels.get(name, name) for name in block_order], linespacing=1.02)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Hold-out R² for log1p(flow)")
    ax.set_ylabel("")
    style_model_axis(ax, "a")

    ax = fig.add_subplot(gs[1, 0])
    dx = np.arange(len(dist_fit))
    ax.plot(dx, dist_fit["observed_mean"], color=COLORS["blue_mid"], marker="o", markersize=7.0, linewidth=1.95, linestyle="-", label="Observed")
    ax.plot(dx, dist_fit["predicted_mean"], color=COLORS["orange_mid"], marker="s", markersize=7.0, linewidth=1.95, linestyle="--", label="Predicted")
    ax.set_xticks(dx)
    ax.set_xticklabels(dist_fit["distance_bin"], rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Mean OD-pair flow")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{value:,.0f}" if value >= 1 else f"{value:g}"))
    style_model_axis(ax, "b")
    ax.legend(
        frameon=False, prop={"family": "Arial", "size": 14.5}, loc="upper right",
        handlelength=1.55, handletextpad=0.50,
    )

    ax = fig.add_subplot(gs[:, 1])
    plot_top = top20.sort_values("gain_importance", ascending=True)
    group_colors = {
        "Origin": COLORS["blue_base"],
        "Destination": COLORS["gold_base"],
        "Interaction": COLORS["olive_base"],
    }
    fy = np.arange(len(plot_top))
    ax.barh(
        fy,
        plot_top["gain_importance"],
        color=plot_top["odi_group"].map(group_colors),
        edgecolor=COLORS["neutral_dark"],
        linewidth=0.35,
    )
    ax.set_yticks(fy)
    feature_tick_labels = {
        "OSM network distance": "OSM network\ndistance",
        "Origin bus-related POIs": "Origin bus-related\nPOIs",
        "Metro/rail-related POIs near park": "Metro/rail-related\nPOIs near park",
        "Origin metro/rail-related POIs": "Origin metro/rail-\nrelated POIs",
        "Bus-related POIs near park": "Bus-related POIs\nnear park",
    }
    feature_labels = [
        feature_tick_labels.get(
            label, textwrap.fill(str(label), width=22, break_long_words=False, break_on_hyphens=False)
        )
        for label in plot_top["feature_label"]
    ]
    ax.set_yticklabels(feature_labels, linespacing=0.98)
    ax.set_xlabel("Gain importance")
    ax.set_ylabel("")
    style_model_axis(ax, "c")
    pie_ax = ax.inset_axes([0.438, 0.025, 0.44, 0.345])
    pie_labels = [f"{row.odi_group}\n{row.gain_share:.0%}" for row in group_share.itertuples(index=False)]
    wedges, label_texts = pie_ax.pie(
        group_share["gain_share"],
        labels=pie_labels,
        colors=[group_colors[group] for group in group_order],
        startangle=90,
        counterclock=False,
        labeldistance=1.15,
        wedgeprops={"edgecolor": "white", "linewidth": 0.7},
        textprops={"fontsize": 15.5, "fontfamily": "Arial", "fontweight": "bold"},
    )
    for text_item in label_texts:
        text_item._scidata_preserve_fontsize = True
    pie_ax.set_aspect("equal")
    pie_ax.set_facecolor("none")

    fig.suptitle("Predictability of pairwise flow in the OD network", x=0.02, y=0.985, ha="left", fontsize=13, fontweight="bold")
    fig.text(
        0.02,
        0.02,
        "Five random OD-pair samples compare feature-block hold-out R² for log1p(flow); panel c audits numerical use of 19 inputs and is not a causal importance ranking.",
        ha="left",
        va="bottom",
        fontsize=8.4,
        color=TOKENS["muted"],
    )
    save_manuscript_plot(fig, "pairflow_predictability")


def build_model_outputs() -> None:
    pairs = read_model_inputs()
    metrics, importance, distance_fit = fit_model_samples(pairs)
    ablation = fit_feature_ablation(pairs)
    render_model_diagnostics(metrics, importance, distance_fit, ablation)
    write_model_feature_audit(MANUSCRIPT_TABLES)
