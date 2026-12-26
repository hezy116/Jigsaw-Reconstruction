"""Step 6: Outpaint-then-Match evaluation on large physical gaps (gap_8 & gap_12).

Evaluates O(N) CPU structure-aware outpainting (linear extrapolation + Telea)
followed by MGC, HGB-v2, and DINOv2+HGB-v3 solvers. Also generates a visual
demo figure ``outpaint_then_match_demo.png``.

Run from jigsaw-project/code:
    python -u experiments/run_step6_outpaint.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BM2 = ROOT / "data" / "benchmark_v2"
P1_OUT = ROOT / "results" / "phase1_v2"
OUT = ROOT / "results" / "phase2_vfm"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_phase1_eval import _df_to_md  # noqa: E402
from experiments.run_step4_dinov2 import _combine_bundle  # noqa: E402
from jigsaw.assemble import solve_portfolio  # noqa: E402
from jigsaw.compat import mgc_matrices  # noqa: E402
from jigsaw.evaluate import load_ground_truth  # noqa: E402
from jigsaw.features_v2 import extract_features_v2, load_model_v2, predict_hgb_v2  # noqa: E402
from jigsaw.global_opt import solve_hybrid_v2  # noqa: E402
from jigsaw.io import list_puzzles, load_puzzle  # noqa: E402
from jigsaw.metrics import evaluate_prediction  # noqa: E402
from jigsaw.outpaint import outpaint_puzzle_images  # noqa: E402
from jigsaw.vfm_dinov2 import DinoV2Extractor  # noqa: E402
from jigsaw.vlm_arbiter import render_grid_rgb  # noqa: E402


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model_v2 = load_model_v2(P1_OUT / "hgb_v2_all.joblib")
    model_v3 = load_model_v2(OUT / "hgb_v3_dino.joblib")
    prior = joblib.load(OUT / "dino_prior.joblib")
    dino_path = ROOT / "data" / "weights" / "dinov2-small"
    extractor = DinoV2Extractor(
        model_name=str(dino_path) if dino_path.exists() else "facebook/dinov2-small",
        img_size=112,
        batch_size=32,
    )

    rows = []
    demo_saved = False

    for gap_px, pad in [(8, 4), (12, 6)]:
        suite_name = f"gap_ladder/gap_{gap_px}"
        root = BM2 / "suites" / "gap_ladder" / f"gap_{gap_px}"
        gt_all = load_ground_truth(root)
        print(f"Step 6 Outpaint-then-Match on {suite_name} (pad={pad}px)...")

        for pid in list_puzzles(root):
            pz = load_puzzle(root, pid)
            R, C_cols = pz.meta.rows, pz.meta.cols
            g = gt_all[pid]

            # Outpaint in O(N)
            t0 = time.perf_counter()
            out_imgs = outpaint_puzzle_images(pz.images, pad=pad, mode="hybrid")
            dt_out = time.perf_counter() - t0

            # 1. MGC portfolio on outpainted pieces
            C_mgc_out = mgc_matrices(out_imgs, piece_ids=pz.piece_ids)
            res_mgc = solve_portfolio(C_mgc_out, R, C_cols, cyclic_repair=True)
            m_mgc = evaluate_prediction(res_mgc.assignment, g, R, C_cols)
            rows.append({"suite": suite_name, "method": "mgc_portfolio_outpaint", "puzzle_id": pid, "exact_solve": m_mgc["exact_solve"], "placement_acc": m_mgc["placement_acc"], "neighbor_h_acc": m_mgc["neighbor_h_acc"], "neighbor_v_acc": m_mgc["neighbor_v_acc"], "outpaint_s": dt_out})

            # 2. HGB-v2 hybrid on outpainted pieces
            b2 = extract_features_v2(out_imgs, pz.piece_ids, None, R, C_cols)
            C_v2_out = predict_hgb_v2(model_v2, b2)
            res_v2 = solve_hybrid_v2(C_v2_out, R, C_cols)
            m_v2 = evaluate_prediction(res_v2.assignment, g, R, C_cols)
            rows.append({"suite": suite_name, "method": "hgb_v2_outpaint", "puzzle_id": pid, "exact_solve": m_v2["exact_solve"], "placement_acc": m_v2["placement_acc"], "neighbor_h_acc": m_v2["neighbor_h_acc"], "neighbor_v_acc": m_v2["neighbor_v_acc"], "outpaint_s": dt_out})

            # 3. HGB-v3 (DINOv2 + Unary) on outpainted pieces
            cls_tok, patch_grid = extractor.extract(out_imgs, cache_path=BM2 / "dino_cache" / f"outpaint_gap_{gap_px}" / f"{pid}.npz")
            b3 = _combine_bundle(b2, cls_tok, patch_grid)
            C_v3_out = predict_hgb_v2(model_v3, b3)
            U = prior.predict_unary(patch_grid, cls_tok, R, C_cols)
            res_v3 = solve_hybrid_v2(C_v3_out, R, C_cols, unary=U, unary_weight=0.35)
            m_v3 = evaluate_prediction(res_v3.assignment, g, R, C_cols)
            rows.append({"suite": suite_name, "method": "hgb_v3_dino_outpaint", "puzzle_id": pid, "exact_solve": m_v3["exact_solve"], "placement_acc": m_v3["placement_acc"], "neighbor_h_acc": m_v3["neighbor_h_acc"], "neighbor_v_acc": m_v3["neighbor_v_acc"], "outpaint_s": dt_out})

            if not demo_saved and gap_px == 8 and m_v3["exact_solve"] == 1:
                fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
                # Show gapped pieces grid (with white gaps) vs outpainted assembled vs GT
                gapped_canvas = render_grid_rgb(pz.images, pz.piece_ids, g, R, C_cols)
                out_canvas = render_grid_rgb(out_imgs, pz.piece_ids, res_v3.assignment, R, C_cols)
                axes[0].imshow(pz.images[0])
                axes[0].set_title("1. Gapped Piece (4px border lost)")
                axes[1].imshow(out_imgs[0])
                axes[1].set_title("2. Outpainted Piece (+4px virtual ring)")
                axes[2].imshow(out_canvas)
                axes[2].set_title(f"3. Outpaint-then-Match ({pid}, Exact=1)")
                for ax in axes:
                    ax.axis("off")
                fig.tight_layout()
                fig.savefig(OUT / "outpaint_then_match_demo.png", dpi=180)
                plt.close(fig)
                demo_saved = True

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "outpaint_runs.csv", index=False)
    agg = (
        df.groupby(["suite", "method"])
        .agg(
            n=("puzzle_id", "count"),
            exact=("exact_solve", "sum"),
            exact_rate=("exact_solve", "mean"),
            placement=("placement_acc", "mean"),
            neighbor_h=("neighbor_h_acc", "mean"),
            neighbor_v=("neighbor_v_acc", "mean"),
        )
        .reset_index()
        .round(4)
    )
    agg.to_csv(OUT / "outpaint_summary.csv", index=False)
    lines = [
        "# Step 6 Outpaint-then-Match Summary (CPU Structure-Aware Outpainting)",
        "",
        "> Note: Unattended SSH to `hezy@10.15.88.104` (CS172) requires interactive auth, so this table benchmarks O(N) CPU structure-aware outpainting locally. Ready-to-run cluster GPU scripts for SD-Inpainting are provided in `code/experiments/cluster_sd_outpaint.py` and `code/experiments/slurm_cs172_outpaint.sh`.",
        "",
        _df_to_md(agg),
        "",
    ]
    (OUT / "outpaint_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
