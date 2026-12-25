"""Image taxonomy and difficulty analysis.

Axes
----
* semantic scene: portrait/figure, narrative/crowd, landscape/nature,
  architecture/interior, still_life, other
* medium: painting, print, drawing, photograph
* computational regime (automatic, from the reference): flat/dark,
  medium, detail-rich

Outputs
-------
results/image_taxonomy.csv
results/image_taxonomy.md
results/figures/difficulty_by_regime.png
results/gallery/scene_types.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
ORIG = ROOT.parent / "project-data" / "02-jigsaw" / "generated"
EXTRA = ROOT / "data" / "open-license" / "generated"
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
GALLERY = RESULTS / "gallery"
LABELS = json.loads((ROOT / "data" / "image_labels.json").read_text(encoding="utf-8"))

COLORS = {"mgc_portfolio": "#f2a600", "lp": "#ee7fac", "learned": "#008a17"}
LABELS_M = {"mgc_portfolio": "MGC portfolio", "lp": "LP + rounding", "learned": "Learned"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append("nan" if np.isnan(v) else f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def features(path: Path) -> dict:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    hist = cv2.calcHist([img], [0], None, [256], [0, 256]).ravel()
    p = hist / hist.sum()
    p = p[p > 0]
    return {
        "edge": float((mag > 40).mean()),
        "flat": float((mag < 10).mean()),
        "entropy": float(-(p * np.log2(p)).sum()),
        "luminance": float(gray.mean() / 255.0),
        "dark_frac": float((gray < 30).mean()),
        "white_frac": float((gray > 225).mean()),
    }


def regime(edge: float) -> str:
    if edge < 0.20:
        return "flat/dark"
    if edge < 0.33:
        return "medium"
    return "detail-rich"


def build_images() -> pd.DataFrame:
    rows = []
    for dataset, labels in [("original", LABELS["original"]), ("extra", LABELS["extra"])]:
        for object_id, meta in labels.items():
            object_id = str(object_id)
            if dataset == "original":
                path = ORIG / "references" / f"{object_id}.png"
            else:
                path = EXTRA / "references" / f"{object_id}_4x5.png"
            f = features(path)
            rows.append(
                dict(
                    dataset=dataset,
                    object_id=object_id,
                    scene=meta["scene"],
                    medium=meta["medium"],
                    note=meta["note"],
                    **f,
                    regime=regime(f["edge"]),
                )
            )
    return pd.DataFrame(rows)


def build_puzzles() -> pd.DataFrame:
    orig = pd.read_csv(RESULTS / "runs.csv")
    orig = orig[orig["method"].isin(["mgc_portfolio", "lp"])].copy()
    orig["dataset"] = "original"
    orig["object_id"] = orig["puzzle_id"].str.split("_").str[0]
    extra = pd.read_csv(RESULTS / "extra" / "runs.csv")
    extra = extra[extra["method"].isin(["mgc_portfolio", "lp"])].copy()
    extra["dataset"] = "extra"

    lo = pd.read_csv(RESULTS / "learned_oof.csv")
    lo = lo[lo["alpha"] == 0.0].copy()
    lo["method"] = "learned"
    lo["dataset"] = "original"
    lo["object_id"] = lo["puzzle_id"].str.split("_").str[0]
    le = pd.read_csv(RESULTS / "extra_learned" / "runs.csv")
    le = le.copy()
    le["method"] = "learned"
    le["dataset"] = "extra"

    cols = ["dataset", "object_id", "method", "size", "puzzle_id", "placement_acc",
            "neighbor_h_acc", "neighbor_v_acc", "exact_solve", "status"]
    frames = []
    for df in [orig, extra, lo, le]:
        d = df.copy()
        if "status" not in d:
            d["status"] = "ok"
        frames.append(d[cols])
    result = pd.concat(frames, ignore_index=True)
    result["object_id"] = result["object_id"].astype(str)
    return result


def aggregate(p: pd.DataFrame, images: pd.DataFrame, by: str) -> pd.DataFrame:
    m = p.merge(images[["dataset", "object_id", by]], on=["dataset", "object_id"], how="left")
    m["placement_eff"] = m["placement_acc"].fillna(0.0)
    return (
        m.groupby(["dataset", "method", by])
        .agg(n=("puzzle_id", "count"), exact=("exact_solve", "sum"),
             exact_rate=("exact_solve", "mean"), placement=("placement_eff", "mean"))
        .reset_index()
        .round(4)
    )


def correlations(p: pd.DataFrame, images: pd.DataFrame) -> pd.DataFrame:
    m = p.merge(images[["dataset", "object_id", "edge", "flat"]], on=["dataset", "object_id"], how="left")
    m["placement_eff"] = m["placement_acc"].fillna(0.0)
    g = (
        m.groupby(["dataset", "object_id", "method", "edge", "flat"])
        .agg(exact_rate=("exact_solve", "mean"), placement=("placement_eff", "mean"))
        .reset_index()
    )
    rows = []
    for (dataset, method), d in g.groupby(["dataset", "method"]):
        if len(d) < 4 or d["exact_rate"].nunique() < 2:
            continue
        r1 = spearmanr(d["edge"], d["exact_rate"])
        r2 = spearmanr(d["flat"], d["exact_rate"])
        r3 = spearmanr(d["edge"], d["placement"])
        r4 = spearmanr(d["flat"], d["placement"])
        rows.append(dict(dataset=dataset, method=method, n_images=len(d),
                         rho_edge_exact=r1.statistic, p_edge_exact=r1.pvalue,
                         rho_flat_exact=r2.statistic, p_flat_exact=r2.pvalue,
                         rho_edge_placement=r3.statistic, p_edge_placement=r3.pvalue,
                         rho_flat_placement=r4.statistic, p_flat_placement=r4.pvalue))
    return pd.DataFrame(rows).round(4)


def by_regime_figure(agg: pd.DataFrame, regime_n: pd.Series) -> None:
    methods = ["mgc_portfolio", "lp", "learned"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), sharey=True)
    for ax, dataset in zip(axes, ["original", "extra"]):
        d = agg[agg.dataset == dataset]
        regimes = ["flat/dark", "medium", "detail-rich"]
        x = np.arange(len(regimes))
        width = 0.055
        for i, m in enumerate(methods):
            dd = d[d.method == m].set_index("regime").reindex(regimes)
            vals = dd["exact_rate"].fillna(0).values
            ns = dd["n"].fillna(0).astype(int).values
            off = (i - 1) * 0.065
            ax.bar(x + off, vals, width=width, color=COLORS[m], edgecolor="white",
                   linewidth=1.5, label=LABELS_M[m], zorder=3)
            for xi, v, n in zip(x + off, vals, ns):
                if n:
                    ax.text(xi, v + 0.02, f"{v*100:.0f}%", ha="center", va="bottom",
                            fontsize=6.8, color=MUTED, rotation=90)
        ax.set_xticks(x, [f"{r}\n(n={int(regime_n.get((dataset, r), 0))})" for r in regimes])
        ax.set_ylim(0, 1.15)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_title("Original Met (69 puzzles)" if dataset == "original" else "Extra Cleveland (24 puzzles)",
                     loc="left", fontsize=10.5, color=INK)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("Exact-solve rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Difficulty by computational regime", x=0.02, ha="left", fontsize=12,
                 fontweight="semibold", color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(FIG / "difficulty_by_regime.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def scene_gallery(images: pd.DataFrame) -> None:
    picks = [
        ("original", "436851", "portrait/figure"),
        ("original", "436879", "narrative/crowd"),
        ("original", "437545", "landscape/nature"),
        ("original", "437189", "architecture/interior"),
        ("original", "436525", "still_life"),
        ("extra", "108501", "other"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.0))
    for ax, (dataset, obj, scene) in zip(axes.ravel(), picks):
        root = ORIG if dataset == "original" else EXTRA
        path = (root / "references" / f"{obj}.png") if dataset == "original" else (root / "references" / f"{obj}_4x5.png")
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(scene, fontsize=9.5, color=INK)
        ax.text(0.5, -0.04, f"{dataset} · {obj}", transform=ax.transAxes, ha="center",
                va="top", fontsize=7.5, color=MUTED)
    fig.suptitle("Scene taxonomy examples", x=0.02, ha="left", fontsize=12,
                 fontweight="semibold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(GALLERY / "scene_types.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    GALLERY.mkdir(parents=True, exist_ok=True)
    images = build_images()
    puzzles = build_puzzles()
    merged = puzzles.merge(images, on=["dataset", "object_id"], how="left")
    merged.to_csv(RESULTS / "image_taxonomy.csv", index=False)

    by_regime = aggregate(puzzles, images, "regime")
    by_scene = aggregate(puzzles, images, "scene")
    by_medium = aggregate(puzzles, images, "medium")
    corr = correlations(puzzles, images)
    regime_n = (
        puzzles.merge(images[["dataset", "object_id", "regime"]], on=["dataset", "object_id"])
        .groupby(["dataset", "regime"])
        .puzzle_id.nunique()
    )

    # Focused tables.
    focus = by_regime[by_regime.method.isin(["mgc_portfolio", "lp", "learned"])]
    scene_focus = by_scene[by_scene.method.isin(["mgc_portfolio", "lp"])]
    medium_focus = by_medium[by_medium.method.isin(["mgc_portfolio", "lp"])]

    # Failure rows: MGC portfolio and LP.
    fails = merged[(merged.exact_solve == 0) & (merged.method.isin(["mgc_portfolio", "lp"]))]
    mgc_fails = fails[fails.method == "mgc_portfolio"][
        ["dataset", "object_id", "size", "scene", "medium", "edge", "flat", "placement_acc", "neighbor_h_acc", "neighbor_v_acc"]
    ]
    lp_counts = (
        fails[fails.method == "lp"]
        .groupby(["dataset", "size", "regime"])
        .size()
        .reset_index(name="n_failed")
    )

    lines = ["# 图像分类与难度分析", "",
             "数据：原 23 张 Met 图 + 新 8 张 Cleveland CC0 图（来源/许可见 `../../data/open-license/README.md`）。", "",
             "分类用于**分析**，不作为 solver 输入。三个轴：", "",
             "- **语义场景**：portrait/figure、narrative/crowd、landscape/nature、architecture/interior、still_life、other。",
             "- **媒介**：painting、print、drawing、photograph。",
             "- **计算难度 regime**（自动，按参考图 edge density）：flat/dark (<0.20)、medium (0.20–0.33)、detail-rich (≥0.33)。",
             "",
             "> 标签由一人粗标；样本小（原 23 图 + 新 8 图），结论应视为假设而非因果。", "",
             "## 数据组成", "",
             md_table(images.groupby(["dataset", "scene"]).size().reset_index(name="n_images")), "",
             md_table(images.groupby(["dataset", "medium"]).size().reset_index(name="n_images")), "",
             "## 按计算难度 regime", "",
             md_table(focus), "",
             "## 按语义场景", "",
             md_table(scene_focus), "",
             "## 按媒介", "",
             md_table(medium_focus), "",
             "## 相关性（图像级，Spearman）", "",
             md_table(corr), "",
             "## MGC portfolio 失败题", "",
             md_table(mgc_fails.round(3)), "",
             "## LP 失败分布", "",
             md_table(lp_counts), "",
             "## 观察", "",
             "1. **计算 regime 比语义场景更能解释 MGC 的失败**：原 69 题中 4 个失败全部是 medium/flat-dark；detail-rich 27/27 exact。",
             "2. 新 Cleveland 集上 MGC portfolio 与 learned 均 24/24 exact；这批图像边缘更强、尺寸更大，属于“更容易”的分布。",
             "3. LP 的失败主要是**尺寸/取整问题**，不是内容：6×8/8×10 的 exact 明显低于 4×5，即使 detail-rich 也会塌缩。",
             "4. learned 在原数据 OOF 与新数据 external 都是 100% exact；它修的是 MGC 在 flat/重复边上的长尾假边，而不是平均 pair 精度。",
             "5. 失败原因可归为四类：平坦/重复区域假边（MGC）、整体循环列错位（MGC）、LP 连续坐标取整塌缩、L1 原始像素差本身无效；语义场景不是单一决定因素。",
             "6. **成功案例**：MGC/learned 在 detail-rich regime 和整个 extra 集上全部 exact；这些图的接缝在颜色/梯度上更独特，best-buddy 的互惠边足以锁住整个网格。",
             "7. **语义场景的解释力有限**：原数据 MGC 在 architecture 5/6、still-life 9/9、narrative 19/21，4 个失败跨 3 个场景；相比之下 regime、方法、尺寸更能解释结果。",
             "8. **媒介差异**：extra 上 LP 在 print/line-art 只有 1/6 exact（painting 5/6），MGC 在四类媒介都是 6/6；线稿/版画可能让 LP 的连续位置与取整更不稳定（n 小，谨慎解读）。",
             "9. 这些分类适合用于报告中的失败分层和错误类型统计，但样本只有 31 张源图；不要把它当作因果结论。",
             ]
    (RESULTS / "image_taxonomy.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    by_regime_figure(by_regime, regime_n)
    scene_gallery(images)
    print("wrote results/image_taxonomy.{csv,md}")
    print(by_regime.to_string(index=False))


if __name__ == "__main__":
    main()
