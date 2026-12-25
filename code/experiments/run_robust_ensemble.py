"""Multi-view ensemble of the corruption-augmented learned model.

Views: raw + Gaussian blur(0.8) + bilateral(5/35/35); model scores are
rank-normalized per view and averaged before best-buddy assembly.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STRESS = ROOT / "data" / "stress"
OUT = ROOT / "results" / "stress_robust"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jigsaw.assemble import assemble, solve_portfolio  # noqa: E402
from jigsaw.compat import CompatMatrices, mgc_matrices  # noqa: E402
from jigsaw.evaluate import load_ground_truth  # noqa: E402
from jigsaw.io import list_puzzles, load_puzzle  # noqa: E402
from jigsaw.learned import extract_features, fuse, load_model, predict_bundle  # noqa: E402
from jigsaw.metrics import evaluate_prediction  # noqa: E402
from jigsaw.robust import preprocess_images  # noqa: E402


def _rank(M: np.ndarray) -> np.ndarray:
    out = np.full_like(M, np.inf, dtype=float)
    finite = np.isfinite(M)
    vals = M[finite]
    if vals.size == 0:
        return out
    order = np.argsort(np.argsort(vals, kind="stable"), kind="stable")
    out[finite] = order / max(1, vals.size - 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="corruptions/clean,corruptions/mild,corruptions/medium,corruptions/severe,corruptions/low_contrast,large,repeated")
    ap.add_argument("--search", choices=["assemble", "portfolio"], default="assemble")
    ap.add_argument("--tag", default="ensemble")
    args = ap.parse_args()
    model = load_model(OUT / "robust_model.joblib")
    suites = [(STRESS / name, name) for name in [x.strip() for x in args.suites.split(",") if x.strip()]]
    rows = []
    for root, name in suites:
        gt = load_ground_truth(root)
        pred_dir = OUT / "ensemble_predictions" / name
        pred_dir.mkdir(parents=True, exist_ok=True)
        t_suite = time.perf_counter()
        for pid in list_puzzles(root):
            pz = load_puzzle(root, pid)
            R, C = pz.meta.rows, pz.meta.cols
            Hs, Vs = [], []
            for mode in ["raw", "blur", "bilateral"]:
                im = pz.images if mode == "raw" else preprocess_images(pz.images, mode)
                Cm = mgc_matrices(im, piece_ids=pz.piece_ids)
                b = extract_features(im, Cm, None, R, C)
                LH, LV = predict_bundle(model, b)
                Hs.append(_rank(LH))
                Vs.append(_rank(LV))
            H = np.mean(Hs, axis=0)
            V = np.mean(Vs, axis=0)
            np.fill_diagonal(H, np.inf)
            np.fill_diagonal(V, np.inf)
            Cmat = CompatMatrices(H=H, V=V, piece_ids=list(pz.piece_ids), method="robust_ensemble")
            t0 = time.perf_counter()
            res = solve_portfolio(Cmat, R, C) if args.search == "portfolio" else assemble(Cmat, R, C)
            dt = time.perf_counter() - t0
            m = evaluate_prediction(res.assignment, gt[pid], R, C)
            rows.append(
                {
                    "suite": name,
                    "size": f"{R}x{C}",
                    "puzzle_id": pid,
                    "placement_acc": m["placement_acc"],
                    "neighbor_h_acc": m["neighbor_h_acc"],
                    "neighbor_v_acc": m["neighbor_v_acc"],
                    "exact_solve": m["exact_solve"],
                    "runtime_s": dt,
                }
            )
            payload = {str(k): [int(r), int(c)] for k, (r, c) in res.assignment.items()}
            (pred_dir / f"{pid}.json").write_text(json.dumps(payload), encoding="utf-8")
        print(name, f"{time.perf_counter()-t_suite:.1f}s")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{args.tag}_runs.csv", index=False)
    agg = (
        df.groupby(["suite", "size"])
        .agg(n=("puzzle_id", "count"), exact=("exact_solve", "sum"),
             placement=("placement_acc", "mean"), neighbor_h=("neighbor_h_acc", "mean"),
             neighbor_v=("neighbor_v_acc", "mean"), runtime=("runtime_s", "median"))
        .reset_index()
        .round(4)
    )
    agg.to_csv(OUT / f"{args.tag}_summary.csv", index=False)
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
