"""Shared typography, axes and export settings for publication plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import seaborn as sns

from .paths import MANUSCRIPT_PLOTS


FONT_FAMILY = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans", "sans-serif"]


MONO_FONT_FAMILY = ["DejaVu Sans Mono", "Consolas", "monospace"]


PAPER_BACKGROUND = "#FFFFFF"


TOKENS = {
    "surface": PAPER_BACKGROUND,
    "panel": "#FFFFFF",
    "ink": "#000000",
    "muted": "#4A4A4A",
    "grid": "#E6E8F0",
    "axis": "#000000",
}


COLORS = {
    "blue_xlight": "#EAF1FE",
    "blue_light": "#CEDFFE",
    "blue_base": "#A3BEFA",
    "blue_mid": "#5477C4",
    "blue_dark": "#2E4780",
    "gold_base": "#FFE15B",
    "gold_mid": "#B8A037",
    "orange_base": "#F0986E",
    "orange_mid": "#CC6F47",
    "olive_base": "#A3D576",
    "olive_mid": "#71B436",
    "pink_base": "#F390CA",
    "pink_mid": "#BD569B",
    "neutral_xlight": "#F4F5F7",
    "neutral_light": "#E2E5EA",
    "neutral_base": "#C5CAD3",
    "neutral_mid": "#7A828F",
    "neutral_dark": "#464C55",
}


def set_style() -> None:
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update(
        {
            "figure.facecolor": TOKENS["surface"],
            "axes.facecolor": TOKENS["panel"],
            "axes.edgecolor": TOKENS["axis"],
            "axes.labelcolor": TOKENS["ink"],
            "axes.titlecolor": TOKENS["ink"],
            "axes.linewidth": 1.0,
            "xtick.color": TOKENS["axis"],
            "ytick.color": TOKENS["axis"],
            "xtick.labelcolor": TOKENS["axis"],
            "ytick.labelcolor": TOKENS["axis"],
            "text.color": TOKENS["ink"],
            "font.family": "sans-serif",
            "font.sans-serif": FONT_FAMILY,
            "font.monospace": MONO_FONT_FAMILY,
            "font.size": 11.5,
            "axes.labelsize": 12.0,
            "xtick.labelsize": 10.8,
            "ytick.labelsize": 10.8,
            "legend.fontsize": 10.2,
            "savefig.dpi": 320,
            "savefig.facecolor": PAPER_BACKGROUND,
            "savefig.transparent": False,
            "savefig.bbox": "tight",
        }
    )


def add_panel_label(ax, label: str) -> None:
    ax.text(
        -0.10,
        1.08,
        label.lower(),
        transform=ax.transAxes,
        fontsize=16.0,
        fontweight="bold",
        va="top",
        ha="left",
        color=TOKENS["ink"],
    )


def clean_axis(ax, *, grid_axis: str | None = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(TOKENS["axis"])
    ax.spines["bottom"].set_color(TOKENS["axis"])
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=TOKENS["grid"], linewidth=0.6, linestyle="-", alpha=0.9)
    else:
        ax.grid(False)
    ax.tick_params(axis="both", length=3.2, width=0.8, colors=TOKENS["axis"], labelcolor=TOKENS["axis"])


def polish_figure(fig) -> None:
    for ax in fig.axes:
        ax.tick_params(axis="both", which="both", colors=TOKENS["axis"], labelcolor=TOKENS["axis"])
        ax.xaxis.label.set_color(TOKENS["axis"])
        ax.yaxis.label.set_color(TOKENS["axis"])
        ax.title.set_color(TOKENS["ink"])
        for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
            tick_label.set_color(TOKENS["axis"])
            tick_label.set_fontfamily("Arial")
        for spine in ax.spines.values():
            if spine.get_visible():
                spine.set_color(TOKENS["axis"])
                spine.set_linewidth(max(spine.get_linewidth(), 0.9))
        legend = ax.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_color(TOKENS["ink"])
                text.set_fontfamily("Arial")
            title = legend.get_title()
            if title is not None:
                title.set_color(TOKENS["ink"])
                title.set_fontfamily("Arial")


def format_date_axis(ax) -> None:
    locator = mdates.AutoDateLocator(minticks=5, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def save_figure(fig, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    polish_figure(fig)
    fig.patch.set_facecolor(PAPER_BACKGROUND)
    save_kwargs = {"facecolor": PAPER_BACKGROUND, "edgecolor": "none", "transparent": False}
    fig.savefig(out_base.with_suffix(".png"), **save_kwargs)
    plt.close(fig)


def format_fraction_axis(ax, axis: str = "x") -> None:
    formatter = plt.FuncFormatter(lambda x, _: f"{x * 100:.0f}%")
    if axis == "x":
        ax.xaxis.set_major_formatter(formatter)
    else:
        ax.yaxis.set_major_formatter(formatter)


def _raise_text_minimum(text, min_size: float) -> None:
    try:
        current = float(text.get_fontsize())
    except (TypeError, ValueError):
        return
    if current < min_size:
        text.set_fontsize(min_size)


def _format_manuscript_plot(fig: plt.Figure) -> None:
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.remove()
        fig._suptitle = None
    for text in list(fig.texts):
        text.remove()

    for ax in fig.axes:
        ax.set_title("")
        ax.set_title("", loc="left")
        ax.set_title("", loc="right")
        ax.xaxis.label.set_size(max(ax.xaxis.label.get_size(), 12.0))
        ax.yaxis.label.set_size(max(ax.yaxis.label.get_size(), 12.0))
        tick_min = float(getattr(ax, "_scidata_tick_min", 10.8))
        for direction, labels in (("x", ax.get_xticklabels()), ("y", ax.get_yticklabels())):
            axis_tick_min = float(getattr(ax, f"_scidata_{direction}tick_min", tick_min))
            ax.tick_params(axis=direction, labelsize=axis_tick_min)
            for tick_label in labels:
                _raise_text_minimum(tick_label, axis_tick_min)

        for text in ax.texts:
            label = text.get_text().strip()
            if len(label) == 1 and label.isalpha():
                text.set_fontsize(16.0)
                text.set_fontweight("bold")
            elif getattr(text, "_scidata_preserve_fontsize", False):
                continue
            else:
                _raise_text_minimum(text, 9.2)

        legend = ax.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                _raise_text_minimum(text, 10.0)
            _raise_text_minimum(legend.get_title(), 10.2)


def save_manuscript_plot(fig: plt.Figure, stem: str) -> None:
    _format_manuscript_plot(fig)
    save_figure(fig, MANUSCRIPT_PLOTS / stem)
