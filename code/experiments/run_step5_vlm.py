"""Step 5: Uncertainty-gated DeepSeek Vision VLM semantic arbitration & re-solve.

Reads precomputed candidates + uncertainty from ``results/phase2_vfm/step4_candidates.json``
(produced by Step 4) and evaluates DeepSeek Vision arbitration across the 96 hard puzzles
in ``gap_8``, ``gap_12``, ``piece_drift``, and ``stress/severe``.

Run from jigsaw-project/code:
    python -u experiments/run_step5_vlm.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "phase2_vfm"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_phase1_eval import _df_to_md  # noqa: E402
from jigsaw.compat import CompatMatrices  # noqa: E402
from jigsaw.evaluate import load_ground_truth  # noqa: E402
from jigsaw.io import load_puzzle  # noqa: E402
from jigsaw.metrics import evaluate_prediction  # noqa: E402
from jigsaw.vlm_arbiter import arbitrate_and_refine, render_grid_rgb  # noqa: E402


def main() -> None:
    cand_path = OUT / "step4_candidates.json"
    items = json.loads(cand_path.read_text(encoding="utf-8"))
    print(f"Loaded {len(items)} hard-suite items from {cand_path.name}")

    # Pick uncertainty gate targeting ~30-40% trigger rate on the 96 hard items
    ptrs = np.array([float(x["uncertainty"]["pointer_viol_rate"]) for x in items])
    muts = np.array([float(x["uncertainty"]["mutual_viol_rate"]) for x in items])
    gate_ptr = 0.22
    gate_mut = 0.26
    gate_gap = 2.5
    gaps = np.array([float(x["uncertainty"].get("top2_energy_gap", 999.0)) for x in items])
    n_trig_est = int(np.sum((ptrs > gate_ptr) | (muts > gate_mut) | (gaps < gate_gap)))
    if n_trig_est > 45:
        gate_ptr = float(np.quantile(ptrs, 0.72))
        gate_mut = float(np.quantile(muts, 0.72))
        gate_gap = 1.5
    print(f"Using uncertainty gate: pointer_viol > {gate_ptr:.4f} or mutual_viol > {gate_mut:.4f} or top2_gap < {gate_gap:.2f} (est {int(np.sum((ptrs > gate_ptr) | (muts > gate_mut) | (gaps < gate_gap)))}/{len(items)})")

    gt_cache: dict[str, dict] = {}
    rows: list[dict] = []
    rescues: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = []

    for idx_item, it in enumerate(items):
        root = Path(it["root"])
        suite = it["suite"]
        pid = it["puzzle_id"]
        R, C_cols = int(it["rows"]), int(it["cols"])
        if str(root) not in gt_cache:
            gt_cache[str(root)] = load_ground_truth(root)
        g = gt_cache[str(root)][pid]

        pz = load_puzzle(root, pid)
        cands = [{int(k): tuple(v) for k, v in c.items()} for c in it["candidates"]]
        C_mat = CompatMatrices(
            H=np.asarray(it["C_H"], dtype=np.float64),
            V=np.asarray(it["C_V"], dtype=np.float64),
            piece_ids=list(it["piece_ids"]),
            method="hgb_v3_dino",
        )
        U = np.asarray(it["U"], dtype=np.float64)

        m_pre = evaluate_prediction(cands[0], g, R, C_cols)
        res = arbitrate_and_refine(
            pz.images,
            C_mat,
            cands,
            it["uncertainty"],
            R,
            C_cols,
            gate_ptr=gate_ptr,
            gate_mut=gate_mut,
            gate_gap=gate_gap,
            unary=U,
            unary_weight=0.35,
        )
        m_post = evaluate_prediction(res.assignment, g, R, C_cols)

        if res.triggered:
            print(
                f"  [{idx_item+1}/{len(items)}] {suite}/{pid}: VLM={res.best_label} "
                f"seams={len(res.bad_seams)} resolve={res.used_resolve} | "
                f"pl {m_pre['placement_acc']:.3f}->{m_post['placement_acc']:.3f} "
                f"exact {m_pre['exact_solve']}->{m_post['exact_solve']} ({res.latency_s:.1f}s)"
            )
            if (m_post["exact_solve"] > m_pre["exact_solve"]) or (m_post["placement_acc"] > m_pre["placement_acc"] + 0.15):
                pre_img = render_grid_rgb(pz.images, pz.piece_ids, cands[0], R, C_cols)
                post_img = render_grid_rgb(pz.images, pz.piece_ids, res.assignment, R, C_cols)
                gt_img = render_grid_rgb(pz.images, pz.piece_ids, g, R, C_cols)
                rescues.append((suite, pid, pre_img, post_img, gt_img))

        rows.append(
            {
                "suite": suite,
                "domain": it["domain"],
                "size": it["size"],
                "puzzle_id": pid,
                "triggered": int(res.triggered),
                "pointer_viol_rate": float(it["uncertainty"]["pointer_viol_rate"]),
                "mutual_viol_rate": float(it["uncertainty"]["mutual_viol_rate"]),
                "pre_exact": m_pre["exact_solve"],
                "post_exact": m_post["exact_solve"],
                "pre_placement": m_pre["placement_acc"],
                "post_placement": m_post["placement_acc"],
                "vlm_best_label": res.best_label,
                "vlm_confidence": res.confidence,
                "bad_seams_count": len(res.bad_seams),
                "used_resolve": int(res.used_resolve),
                "latency_s": res.latency_s,
                "reason": res.reason,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "vlm_runs.csv", index=False)

    agg = (
        df.groupby("suite")
        .agg(
            n=("puzzle_id", "count"),
            triggered=("triggered", "sum"),
            pre_exact=("pre_exact", "sum"),
            post_exact=("post_exact", "sum"),
            pre_placement=("pre_placement", "mean"),
            post_placement=("post_placement", "mean"),
            mean_latency_s=("latency_s", "mean"),
        )
        .reset_index()
        .round(4)
    )
    agg.to_csv(OUT / "vlm_summary.csv", index=False)

    # Pareto curve: sweep pointer_viol_rate thresholds over the observed results
    thresholds = sorted(set(df["pointer_viol_rate"].tolist() + [0.0, 1.0]))
    pareto_pts = []
    for thr in thresholds:
        use_post = df["triggered"].astype(bool) & (df["pointer_viol_rate"] >= thr)
        trig_rate = float(use_post.mean())
        acc_pl = float(np.where(use_post, df["post_placement"], df["pre_placement"]).mean())
        acc_ex = float(np.where(use_post, df["post_exact"], df["pre_exact"]).mean())
        pareto_pts.append((trig_rate, acc_pl, acc_ex))
    pareto_pts.sort(key=lambda t: t[0])

    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    ax.plot([p[0] * 100 for p in pareto_pts], [p[1] * 100 for p in pareto_pts], marker="o", linewidth=2, label="Placement (%)")
    ax.plot([p[0] * 100 for p in pareto_pts], [p[2] * 100 for p in pareto_pts], marker="s", linewidth=2, label="Exact Solve (%)")
    ax.set_title("Uncertainty-Gated DeepSeek VLM: Accuracy vs Trigger Rate")
    ax.set_xlabel("VLM Trigger Rate on Hard Pool (%)")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT / "vlm_pareto_curve.png", dpi=180)
    plt.close(fig)

    # Visual rescue sheet (up to 4 rescues)
    if rescues:
        sheet_rows = []
        for suite, pid, pre_im, post_im, gt_im in rescues[:4]:
            h = 240
            def _rsz(im):
                w = max(32, int(round(im.shape[1] * (h / im.shape[0]))))
                return cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
            row_im = np.hstack([_rsz(pre_im), _rsz(post_im), _rsz(gt_im)])
            sheet_rows.append(row_im)
        max_w = max(r.shape[1] for r in sheet_rows)
        norm_rows = []
        for r in sheet_rows:
            if r.shape[1] < max_w:
                pad = np.full((r.shape[0], max_w, 3), 245, dtype=np.uint8)
                pad[:, : r.shape[1]] = r
                norm_rows.append(pad)
            else:
                norm_rows.append(r)
        cv2.imwrite(str(OUT / "vlm_rescues.jpg"), cv2.cvtColor(np.vstack(norm_rows), cv2.COLOR_RGB2BGR))

    lines = [
        "# Step 5 Uncertainty-Gated DeepSeek VLM Summary",
        "",
        f"- Total hard puzzles evaluated: **{len(df)}**",
        f"- Triggered VLM calls: **{int(df['triggered'].sum())}/{len(df)}** ({df['triggered'].mean()*100:.1f}%)",
        f"- Pre-VLM exact: **{int(df['pre_exact'].sum())}** | Post-VLM exact: **{int(df['post_exact'].sum())}**",
        f"- Pre-VLM placement: **{df['pre_placement'].mean():.4f}** | Post-VLM placement: **{df['post_placement'].mean():.4f}**",
        "",
        _df_to_md(agg),
        "",
    ]
    (OUT / "vlm_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
