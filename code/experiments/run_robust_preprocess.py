"""Test preprocessing / TTA for MGC portfolio on stress corruptions.

Run from jigsaw-project/code:
    python experiments/run_robust_preprocess.py --levels severe --modes raw,blur,clahe,bilateral,gray3,tta
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STRESS = ROOT / "data" / "stress" / "corruptions"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jigsaw.assemble import solve_portfolio  # noqa: E402
from jigsaw.compat import mgc_matrices  # noqa: E402
from jigsaw.evaluate import load_ground_truth  # noqa: E402
from jigsaw.io import list_puzzles, load_puzzle  # noqa: E402
from jigsaw.metrics import evaluate_prediction  # noqa: E402
from jigsaw.robust import preprocess_images, tta_mgc_matrices  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="mild,medium,severe,low_contrast")
    ap.add_argument("--modes", default="raw,blur,clahe,bilateral,gray3,unsharp,tta")
    ap.add_argument("--out", default=str(ROOT / "results" / "stress_preprocess"))
    args = ap.parse_args()
    levels = [x.strip() for x in args.levels.split(",") if x.strip()]
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    for level in levels:
        data_root = STRESS / level
        gt = load_ground_truth(data_root)
        rows = []
        for pid in list_puzzles(data_root):
            pz = load_puzzle(data_root, pid)
            g = gt[pid]
            R, C = pz.meta.rows, pz.meta.cols
            for mode in modes:
                t0 = time.perf_counter()
                if mode == "tta":
                    Cmat = tta_mgc_matrices(pz.images, pz.piece_ids)
                else:
                    im = preprocess_images(pz.images, mode)
                    Cmat = mgc_matrices(im, piece_ids=pz.piece_ids)
                res = solve_portfolio(Cmat, R, C)
                dt = time.perf_counter() - t0
                m = evaluate_prediction(res.assignment, g, R, C)
                rows.append(
                    {
                        "level": level,
                        "mode": mode,
                        "size": f"{R}x{C}",
                        "puzzle_id": pid,
                        "placement_acc": m["placement_acc"],
                        "neighbor_h_acc": m["neighbor_h_acc"],
                        "neighbor_v_acc": m["neighbor_v_acc"],
                        "exact_solve": m["exact_solve"],
                        "runtime_s": dt,
                    }
                )
        df = pd.DataFrame(rows)
        df.to_csv(out_root / f"{level}.csv", index=False)
        agg = (
            df.groupby(["mode", "size"])
            .agg(n=("puzzle_id", "count"), exact=("exact_solve", "sum"),
                 placement=("placement_acc", "mean"), neighbor_h=("neighbor_h_acc", "mean"),
                 neighbor_v=("neighbor_v_acc", "mean"), runtime=("runtime_s", "median"))
            .reset_index()
            .round(4)
        )
        agg.to_csv(out_root / f"{level}_summary.csv", index=False)
        print(f"=== {level} ===")
        print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
