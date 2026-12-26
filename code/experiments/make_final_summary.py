"""Aggregate Milestone 1, 2 & 3 (GPU Cluster) results into master_summary and figures.

Run from jigsaw-project/code:
    python experiments/make_final_summary.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P1 = ROOT / "results" / "phase1_v2"
P2 = ROOT / "results" / "phase2_vfm"
P3 = ROOT / "results" / "phase3_gpu"
OUT = ROOT / "results" / "final_summary"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_phase1_eval import _df_to_md  # noqa: E402


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames = []

    p1 = pd.read_csv(P1 / "runs.csv")
    frames.append(p1[["suite", "method", "puzzle_id", "exact_solve", "placement_acc", "neighbor_h_acc", "neighbor_v_acc"]])

    if (P2 / "step4_runs.csv").exists():
        p2 = pd.read_csv(P2 / "step4_runs.csv")
        frames.append(p2[["suite", "method", "puzzle_id", "exact_solve", "placement_acc", "neighbor_h_acc", "neighbor_v_acc"]])

    if (P2 / "vlm_runs.csv").exists():
        vlm = pd.read_csv(P2 / "vlm_runs.csv")
        vlm_df = pd.DataFrame(
            {
                "suite": vlm["suite"],
                "method": "hgb_v3_dino_vlm",
                "puzzle_id": vlm["puzzle_id"],
                "exact_solve": vlm["post_exact"],
                "placement_acc": vlm["post_placement"],
                "neighbor_h_acc": np.nan,
                "neighbor_v_acc": np.nan,
            }
        )
        frames.append(vlm_df)

    if (P2 / "outpaint_runs.csv").exists():
        op = pd.read_csv(P2 / "outpaint_runs.csv")
        frames.append(op[["suite", "method", "puzzle_id", "exact_solve", "placement_acc", "neighbor_h_acc", "neighbor_v_acc"]])

    if (P3 / "phase3_runs.csv").exists():
        p3 = pd.read_csv(P3 / "phase3_runs.csv")
        frames.append(p3[["suite", "method", "puzzle_id", "exact_solve", "placement_acc", "neighbor_h_acc", "neighbor_v_acc"]])

    if (P3 / "transformer_runs.csv").exists():
        tr = pd.read_csv(P3 / "transformer_runs.csv")
        frames.append(tr[["suite", "method", "puzzle_id", "exact_solve", "placement_acc", "neighbor_h_acc", "neighbor_v_acc"]])

    df = pd.concat(frames, ignore_index=True)
    agg = (
        df.groupby(["suite", "method"])
        .agg(
            n=("puzzle_id", "count"),
            exact=("exact_solve", "sum"),
            exact_rate=("exact_solve", "mean"),
            placement=("placement_acc", "mean"),
        )
        .reset_index()
        .round(4)
    )
    agg.to_csv(OUT / "master_summary.csv", index=False)

    lines = ["# Master Experiment Summary (Steps 1–6 + Cluster GPU Phase 3)", "", _df_to_md(agg), ""]
    (OUT / "master_summary.md").write_text("\n".join(lines), encoding="utf-8")

    # Fig 1: Full Gap Phase-Transition Curve (Gap 0..12px)
    gap_methods = [
        ("mgc_portfolio_v2", "MGC Portfolio (v2)", "--", "o"),
        ("learned_v1", "Learned-HGB v1 (18-feat)", "--", "v"),
        ("hgb_v2_hybrid", "HGB-v2 + Loop/Hybrid", "-", "s"),
        ("seamnet_only_hybrid", "SeamCNN2D-Only (GPU)", "-.", "^"),
        ("hgb_v3_dino_unary", "HGB-v3 (v2 + DINOv2 + Unary)", "-", "D"),
        ("hgb_v4_gpu_full", "HGB-v4 GPU (SeamNet + DINOv2Base + SigLIP)", "-", "P"),
        ("hgb_v3_dino_vlm", "+ DeepSeek VLM Arbiter", "-", "*"),
    ]
    gap_df = df[df["suite"].str.startswith("gap_ladder/gap_")].copy()
    gap_df["gap_px"] = gap_df["suite"].str.extract(r"gap_(\d+)").astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    for m_key, label, ls, mk in gap_methods:
        sub = gap_df[gap_df["method"] == m_key]
        if sub.empty:
            continue
        g_agg = sub.groupby("gap_px")[["exact_solve", "placement_acc"]].mean().reset_index()
        axes[0].plot(g_agg["gap_px"], g_agg["exact_solve"] * 100.0, linestyle=ls, marker=mk, linewidth=2, markersize=6, label=label)
        axes[1].plot(g_agg["gap_px"], g_agg["placement_acc"] * 100.0, linestyle=ls, marker=mk, linewidth=2, markersize=6, label=label)

    for ax, title, ylabel in [
        (axes[0], "Exact Solve Rate vs Physical Gap (6x8)", "Exact Solve (%)"),
        (axes[1], "Placement Accuracy vs Physical Gap (6x8)", "Placement Accuracy (%)"),
    ]:
        ax.set_title(title)
        ax.set_xlabel("Physical Gap Between Pieces (px)")
        ax.set_ylabel(ylabel)
        ax.set_xticks([0, 2, 4, 8, 12])
        ax.set_ylim(-3, 105)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_gap_phase_transition.png", dpi=200)
    plt.close(fig)

    # Fig 2: Suite Evolution Bar Chart
    suites_order = ["clean_4domain", "stress/severe", "piece_drift", "gap_ladder/gap_4", "gap_ladder/gap_8", "gap_ladder/gap_12"]
    methods_order = ["mgc_portfolio_v2", "learned_v1", "hgb_v2_hybrid", "hgb_v3_dino_unary", "hgb_v4_gpu_full"]
    avail_methods = [m for m in methods_order if m in df["method"].unique()]
    sub2 = df[df["suite"].isin(suites_order) & df["method"].isin(avail_methods)]
    piv = (sub2.groupby(["suite", "method"])["exact_solve"].mean().unstack("method") * 100.0).reindex(index=suites_order, columns=avail_methods)
    ax = piv.plot(kind="bar", figsize=(12.0, 4.9), rot=15)
    ax.set_title("Exact Solve Rate Across Real-World & Stress Suites (%)")
    ax.set_ylabel("Exact Solve (%)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Method", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "fig2_suite_evolution.png", dpi=200)
    plt.close()

    # Fig 8: 4-Paradigm Showdown on 6x8 (Exact & Placement)
    p4_suites = ["clean_4domain", "gap_ladder/gap_4", "gap_ladder/gap_8", "gap_ladder/gap_12", "piece_drift"]
    p4_methods = [
        ("mgc_portfolio_v2", "1. Classical (MGC)"),
        ("hgb_v2_hybrid", "2. Tabular ML + Loop"),
        ("transformer_sinkhorn", "3. E2E Transformer+Sinkhorn"),
        ("seamnet_only_hybrid", "4a. E2E SeamCNN2D + Loop"),
        ("hgb_v3_dino_unary", "4b. Neuro-Symbolic (DINOv2+Unary)"),
        ("hgb_v4_gpu_full", "4c. Neuro-Symbolic GPU (SeamNet+VFM)"),
    ]
    # Filter to 6x8 puzzles for clean_4domain so all 5 suites are 6x8 (n=24 each)
    df_6x8 = df[df["suite"].isin(p4_suites) & df["puzzle_id"].str.endswith("_6x8")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    x_idx = np.arange(len(p4_suites))
    width = 0.13
    for idx_m, (m_key, lbl) in enumerate(p4_methods):
        sub = df_6x8[df_6x8["method"] == m_key]
        if sub.empty:
            continue
        vals_ex = [sub[sub["suite"] == s]["exact_solve"].mean() * 100.0 for s in p4_suites]
        vals_pl = [sub[sub["suite"] == s]["placement_acc"].mean() * 100.0 for s in p4_suites]
        offset = (idx_m - (len(p4_methods) - 1) / 2.0) * width
        axes[0].bar(x_idx + offset, vals_ex, width=width, label=lbl)
        axes[1].bar(x_idx + offset, vals_pl, width=width, label=lbl)

    short_labels = ["clean (6x8)", "gap_4", "gap_8", "gap_12", "piece_drift"]
    for ax, title, ylabel in [
        (axes[0], "4-Paradigm Showdown (6x8): Exact Solve (%)", "Exact Solve (%)"),
        (axes[1], "4-Paradigm Showdown (6x8): Placement Accuracy (%)", "Placement Accuracy (%)"),
    ]:
        ax.set_title(title)
        ax.set_xticks(x_idx)
        ax.set_xticklabels(short_labels, rotation=12)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 108)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7.2)
    fig.tight_layout()
    fig.savefig(OUT / "fig8_4paradigm_comparison.png", dpi=200)
    plt.close(fig)

    # Copy supporting visual artifacts into final_summary
    for src, dst_name in [
        (P1 / "uncertainty_calibration.png", "fig3_uncertainty_calibration.png"),
        (P2 / "vlm_pareto_curve.png", "fig4_vlm_pareto.png"),
        (P2 / "outpaint_then_match_demo.png", "fig5_outpaint_demo.png"),
        (P2 / "vlm_rescues.jpg", "fig6_vlm_rescues.jpg"),
        (P3 / "fig7_gpu_sdxl_outpaint_demo.png", "fig7_gpu_sdxl_outpaint_demo.png"),
    ]:
        if src.exists():
            shutil.copy2(src, OUT / dst_name)

    print(f"Master summary and figures saved under {OUT}")


if __name__ == "__main__":
    main()
