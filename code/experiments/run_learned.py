"""Learn a seam classifier with grouped OOF CV and test fusion with MGC.

Usage (from jigsaw-project/code):
    python experiments/run_learned.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jigsaw.assemble import assemble, solve_portfolio  # noqa: E402
from jigsaw.compat import mgc_matrices  # noqa: E402
from jigsaw.evaluate import load_ground_truth  # noqa: E402
from jigsaw.learned import extract_features, fuse, train_oof  # noqa: E402
from jigsaw.io import DEFAULT_DATA_ROOT, list_puzzles, load_puzzle  # noqa: E402
from jigsaw.metrics import evaluate_prediction  # noqa: E402

RESULTS = ROOT / "results"


def pair_metrics(M: np.ndarray, y: np.ndarray, n: int) -> tuple[float, float]:
    true_idx = np.flatnonzero(y == 1)
    if true_idx.size == 0:
        return np.nan, np.nan
    order = np.argsort(M, axis=1, kind="stable")
    ranks = []
    for flat in true_idx:
        i, j = divmod(int(flat), n)
        ranks.append(int(np.where(order[i] == j)[0][0]))
    ranks = np.asarray(ranks)
    return float((ranks == 0).mean()), float((1.0 / (ranks + 1)).mean())


def main() -> None:
    gt = load_ground_truth()
    puzzles = list_puzzles()
    bundles = {}
    mgc = {}
    object_of = {}
    t0 = time.perf_counter()
    for pid in puzzles:
        pz = load_puzzle(DEFAULT_DATA_ROOT, pid)
        C = mgc_matrices(pz.images, piece_ids=pz.piece_ids)
        bundles[pid] = extract_features(pz.images, C, gt[pid], pz.meta.rows, pz.meta.cols)
        mgc[pid] = C
        object_of[pid] = pz.meta.object_id
    print(f"features: {time.perf_counter()-t0:.1f}s")

    t0 = time.perf_counter()
    oof, metrics = train_oof(bundles, object_of, n_splits=5, seed=0, neg_per_pos=4)
    print(f"train OOF: {time.perf_counter()-t0:.1f}s")
    print(json.dumps(metrics, indent=2))

    # Save OOF learned-only predictions for visual inspection.
    pred_dir = RESULTS / "learned_oof_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for pid in puzzles:
        pz = load_puzzle(DEFAULT_DATA_ROOT, pid)
        LH, LV = oof[pid]
        Cf = fuse(mgc[pid], LH, LV, 0.0)
        res = assemble(Cf, pz.meta.rows, pz.meta.cols)
        payload = {str(k): [int(r), int(c)] for k, (r, c) in res.assignment.items()}
        (pred_dir / f"{pid}.json").write_text(json.dumps(payload), encoding="utf-8")

    # MGC pair metrics for reference.
    mgc_top1_h = mgc_top1_v = mgc_mrr_h = mgc_mrr_v = 0.0
    n_h = n_v = 0
    for pid in puzzles:
        b = bundles[pid]
        C = mgc[pid]
        n = len(b.piece_ids)
        t1h, mrh = pair_metrics(C.H, b.y_H, n)
        t1v, mrv = pair_metrics(C.V, b.y_V, n)
        npos_h = int(b.y_H.sum())
        npos_v = int(b.y_V.sum())
        mgc_top1_h += t1h * npos_h
        mgc_mrr_h += mrh * npos_h
        mgc_top1_v += t1v * npos_v
        mgc_mrr_v += mrv * npos_v
        n_h += npos_h
        n_v += npos_v
    mgc_metrics = {
        "top1_h": mgc_top1_h / max(1, n_h),
        "top1_v": mgc_top1_v / max(1, n_v),
        "mrr_h": mgc_mrr_h / max(1, n_h),
        "mrr_v": mgc_mrr_v / max(1, n_v),
    }
    print("MGC pair metrics", json.dumps(mgc_metrics, indent=2))

    rows = []
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        for pid in puzzles:
            pz = load_puzzle(DEFAULT_DATA_ROOT, pid)
            LH, LV = oof[pid]
            Cf = fuse(mgc[pid], LH, LV, alpha)
            res = assemble(Cf, pz.meta.rows, pz.meta.cols)
            m = evaluate_prediction(res.assignment, gt[pid], pz.meta.rows, pz.meta.cols)
            rows.append(
                dict(
                    method=f"fused_a{alpha}",
                    alpha=alpha,
                    size=f"{pz.meta.rows}x{pz.meta.cols}",
                    puzzle_id=pid,
                    placement_acc=m["placement_acc"],
                    neighbor_h_acc=m["neighbor_h_acc"],
                    neighbor_v_acc=m["neighbor_v_acc"],
                    exact_solve=m["exact_solve"],
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "learned_oof.csv", index=False)
    agg = (
        df.groupby(["alpha", "size"])
        .agg(
            n=("puzzle_id", "count"),
            placement=("placement_acc", "mean"),
            neighbor_h=("neighbor_h_acc", "mean"),
            neighbor_v=("neighbor_v_acc", "mean"),
            exact=("exact_solve", "sum"),
        )
        .round(4)
    )
    print(agg.to_string())
    (RESULTS / "learned_summary.json").write_text(
        json.dumps(
            {
                "learned_pair_metrics": metrics,
                "mgc_pair_metrics": mgc_metrics,
                "fusion": agg.reset_index().to_dict(orient="records"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Best alpha full portfolio run, for the report's main table.
    best_alpha = float(agg.groupby("alpha")["placement"].mean().idxmax())
    print("best alpha", best_alpha)
    rows = []
    for pid in puzzles:
        pz = load_puzzle(DEFAULT_DATA_ROOT, pid)
        LH, LV = oof[pid]
        Cf = fuse(mgc[pid], LH, LV, best_alpha)
        res = solve_portfolio(Cf, pz.meta.rows, pz.meta.cols)
        m = evaluate_prediction(res.assignment, gt[pid], pz.meta.rows, pz.meta.cols)
        rows.append(
            dict(
                method=f"learned_fusion_a{best_alpha}",
                alpha=best_alpha,
                size=f"{pz.meta.rows}x{pz.meta.cols}",
                puzzle_id=pid,
                placement_acc=m["placement_acc"],
                neighbor_h_acc=m["neighbor_h_acc"],
                neighbor_v_acc=m["neighbor_v_acc"],
                exact_solve=m["exact_solve"],
                status=res.status,
            )
        )
    df2 = pd.DataFrame(rows)
    df2.to_csv(RESULTS / "learned_fusion_portfolio.csv", index=False)
    print(
        df2.groupby("size")
        .agg(
            n=("puzzle_id", "count"),
            placement=("placement_acc", "mean"),
            neighbor_h=("neighbor_h_acc", "mean"),
            neighbor_v=("neighbor_v_acc", "mean"),
            exact=("exact_solve", "sum"),
        )
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
