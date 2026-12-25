"""Static report figures from results/*.csv.

Run from jigsaw-project/code:
    python experiments/make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Validated categorical palette (dataviz reference; light mode, all adjacent
# checks pass). Direct labels are present because four slots are below 3:1.
COLORS = {
    "l1_bb": "#257de0",
    "mgc_bb": "#f47230",
    "mgc_pointer": "#00b894",
    "mgc_portfolio": "#f2a600",
    "lp": "#ee7fac",
    "learned": "#008a17",
}
LABELS = {
    "l1_bb": "L1/SSD + BB",
    "mgc_bb": "MGC + BB",
    "mgc_pointer": "MGC pointer",
    "mgc_portfolio": "MGC portfolio",
    "lp": "LP + rounding",
    "learned": "Learned (OOF)",
}
ORDER = ["l1_bb", "mgc_bb", "mgc_pointer", "mgc_portfolio", "lp", "learned"]
SIZES = ["4x5", "6x8", "8x10"]
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
BASE = "#c2c2c2"


def style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
            "font.size": 9,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": BASE,
            "axes.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 8,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def _load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    runs = pd.read_csv(RESULTS / "runs.csv")
    runs["placement_eff"] = runs["placement_acc"].fillna(0.0)
    agg = (
        runs.groupby(["method", "size"])
        .agg(
            exact_rate=("exact_solve", "mean"),
            placement=("placement_eff", "mean"),
            runtime=("runtime_s", "median"),
        )
        .reset_index()
    )
    learned = pd.read_csv(RESULTS / "learned_oof.csv")
    learned = learned[learned["alpha"] == 0.0]
    lagg = (
        learned.groupby("size")
        .agg(exact_rate=("exact_solve", "mean"), placement=("placement_acc", "mean"))
        .reset_index()
    )
    lagg["method"] = "learned"
    lagg["runtime"] = np.nan
    agg = pd.concat([agg, lagg[["method", "size", "exact_rate", "placement", "runtime"]]], ignore_index=True)
    content = pd.read_csv(RESULTS / "content_analysis.csv")
    return agg, learned, content


def _pivot(agg: pd.DataFrame, field: str) -> pd.DataFrame:
    return agg.pivot(index="method", columns="size", values=field).reindex(
        index=ORDER, columns=SIZES
    )


def _header(ax, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, fontweight="semibold", pad=18, color=INK)
    ax.text(
        0,
        1.02,
        subtitle,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
        color=MUTED,
    )


def exact_chart(agg: pd.DataFrame) -> None:
    tab = _pivot(agg, "exact_rate")
    x = np.arange(len(SIZES))
    width = 0.045
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    for i, m in enumerate(ORDER):
        vals = tab.loc[m].values
        off = (i - (len(ORDER) - 1) / 2) * 0.05
        ax.bar(
            x + off,
            vals,
            width=width,
            color=COLORS[m],
            edgecolor="white",
            linewidth=1.5,
            label=LABELS[m],
            zorder=3,
        )
        for xi, v in zip(x + off, vals):
            if np.isnan(v):
                continue
            ax.text(xi, v + 0.02, f"{v*100:.0f}%", ha="center", va="bottom",
                    fontsize=6.8, color=MUTED, rotation=90)
    ax.set_xticks(x, SIZES)
    ax.set_ylim(0, 1.18)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Exact solves")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    _header(
        ax,
        "Exact solves by grid size",
        "23 puzzles per size; learned is grouped out-of-fold. Values are exact-solve rates.",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=6, fontsize=8,
              handlelength=1.0, columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(FIG / "exact_rate_by_size.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def placement_chart(agg: pd.DataFrame) -> None:
    tab = _pivot(agg, "placement")
    x = np.arange(len(SIZES))
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    for m in ORDER:
        vals = tab.loc[m].values.astype(float)
        ax.plot(
            x,
            vals,
            color=COLORS[m],
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=2,
            label=LABELS[m],
            zorder=3,
        )
    # Selective end labels (learned, portfolio) plus legend for the rest.
    for m, dy in [("learned", 0.035), ("mgc_portfolio", -0.05)]:
        v = tab.loc[m].iloc[-1]
        ax.text(2.06, v + dy, f"{LABELS[m]}  {v:.2f}", fontsize=8, color=INK, va="center")
    ax.set_xticks(x, SIZES)
    ax.set_xlim(-0.15, 3.05)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Placement accuracy")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    _header(
        ax,
        "Placement accuracy by grid size",
        "No-grid pointer runs count as 0; learned is grouped out-of-fold.",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=6, fontsize=8,
              handlelength=1.4, columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(FIG / "placement_by_size.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def runtime_chart(agg: pd.DataFrame) -> None:
    methods = ["l1_bb", "mgc_bb", "mgc_pointer", "mgc_portfolio", "lp"]
    tab = _pivot(agg, "runtime").loc[methods]
    x = np.arange(len(SIZES))
    width = 0.09
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    for i, m in enumerate(methods):
        vals = tab.loc[m].values.astype(float)
        off = (i - (len(methods) - 1) / 2) * 0.1
        ax.bar(
            x + off,
            vals,
            width=width,
            color=COLORS[m],
            edgecolor="white",
            linewidth=1.5,
            label=LABELS[m],
            zorder=3,
        )
        for xi, v in zip(x + off, vals):
            ax.text(xi, v * 1.12, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=6.5, color=MUTED, rotation=90)
    ax.set_yscale("log")
    ax.set_xticks(x, SIZES)
    ax.set_ylim(0.003, 2.5)
    ax.set_ylabel("Median runtime (s, log)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    _header(
        ax,
        "Solver runtime by grid size",
        "CPU, single process, compatibility + assembly; learned omitted (feature extraction ~1–4 s/puzzle).",
    )
    ax.legend(loc="upper left", ncol=3, fontsize=8, handlelength=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "runtime_by_size.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def content_chart(content: pd.DataFrame) -> None:
    cats = ["flat/dark", "medium", "detail-rich"]
    n = {"flat/dark": 27, "medium": 15, "detail-rich": 27}
    port = content[content["method"] == "mgc_portfolio"].set_index("content")
    learned = {"flat/dark": 27, "medium": 15, "detail-rich": 27}
    x = np.arange(len(cats))
    width = 0.055
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    series = [("MGC portfolio", [int(port.loc[c, "exact"]) for c in cats], COLORS["mgc_portfolio"]),
              ("Learned (OOF)", [learned[c] for c in cats], COLORS["learned"])]
    for i, (name, vals, color) in enumerate(series):
        off = (i - 0.5) * 0.065
        ax.bar(x + off, vals, width=width, color=color, edgecolor="white",
               linewidth=1.5, label=name, zorder=3)
    for xi, c in zip(x, cats):
        p = int(port.loc[c, "exact"])
        l = learned[c]
        ax.text(xi, max(p, l) + 1.4, f"{p}/{n[c]} vs {l}/{n[c]}",
                ha="center", va="bottom", fontsize=8.2, color=MUTED)
    ax.set_xticks(x, [f"{c}\n(n={n[c]})" for c in cats])
    ax.set_xlim(-0.5, len(cats) - 0.5)
    ax.set_ylim(0, 34)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_ylabel("Exact solves")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    _header(
        ax,
        "Exact solves by image content",
        "Bars: MGC portfolio (left) vs learned OOF (right); counts per stratum.",
    )
    ax.legend(loc="upper left", ncol=2, fontsize=8, handlelength=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "content_exact.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    agg, learned, content = _load()
    exact_chart(agg)
    placement_chart(agg)
    runtime_chart(agg)
    content_chart(content)
    print(f"wrote 4 figures to {FIG}")


if __name__ == "__main__":
    main()
