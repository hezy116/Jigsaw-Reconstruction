"""Run the classical baselines on all 69 puzzles and write results.

Usage (from jigsaw-project/code):
    python experiments/run_baselines.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # jigsaw-project
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/

from jigsaw.assemble import assemble, assemble_pointer, solve_portfolio  # noqa: E402
from jigsaw.compat import calibrate_directions, l1_matrices, mgc_matrices  # noqa: E402
from jigsaw.evaluate import load_ground_truth  # noqa: E402
from jigsaw.improve import grid_cost, local_search  # noqa: E402
from jigsaw.io import DEFAULT_DATA_ROOT, list_puzzles, load_puzzle  # noqa: E402
from jigsaw.lp_solver import solve_lp  # noqa: E402
from jigsaw.metrics import evaluate_prediction  # noqa: E402

RESULTS = ROOT / "results"
PRED_DIR = RESULTS / "predictions"


def _pred_dict(assignment: dict[int, tuple[int, int]]) -> dict[str, list[int]]:
    return {str(pid): [int(r), int(c)] for pid, (r, c) in assignment.items()}


def _surrogate(assignment, C, rows, cols):
    H, V = calibrate_directions(C.H, C.V, method="median")
    idx = {pid: i for i, pid in enumerate(C.piece_ids)}
    grid = {slot: idx[pid] for pid, slot in assignment.items()}
    return grid_cost(grid, H, V, rows, cols)


def main() -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    gt = load_ground_truth()
    rows = []
    for pid in list_puzzles():
        puzzle = load_puzzle(DEFAULT_DATA_ROOT, pid)
        g = gt[pid]
        R, Co = puzzle.meta.rows, puzzle.meta.cols
        size = f"{R}x{Co}"

        # Recompute compatibility inside each timed method for a fair runtime.
        def run_l1_bb():
            C = l1_matrices(puzzle.images, piece_ids=puzzle.piece_ids)
            return assemble(C, R, Co), C

        def run_mgc_bb():
            C = mgc_matrices(puzzle.images, piece_ids=puzzle.piece_ids)
            return assemble(C, R, Co), C

        def run_mgc_repair():
            C = mgc_matrices(puzzle.images, piece_ids=puzzle.piece_ids)
            base = assemble(C, R, Co)
            imp = local_search(base.assignment, C, R, Co)
            return base, C, imp

        def run_pointer():
            C = mgc_matrices(puzzle.images, piece_ids=puzzle.piece_ids)
            return assemble_pointer(C, R, Co), C

        def run_portfolio():
            C = mgc_matrices(puzzle.images, piece_ids=puzzle.piece_ids)
            return solve_portfolio(C, R, Co), C

        def run_lp():
            C = mgc_matrices(puzzle.images, piece_ids=puzzle.piece_ids)
            return solve_lp(C, R, Co), C

        for method in ["l1_bb", "mgc_bb", "mgc_bb_repair", "mgc_pointer", "mgc_portfolio", "lp"]:
            t0 = time.perf_counter()
            status = "ok"
            extra = {}
            try:
                if method == "l1_bb":
                    res, C = run_l1_bb()
                elif method == "mgc_bb":
                    res, C = run_mgc_bb()
                elif method == "mgc_bb_repair":
                    base, C, imp = run_mgc_repair()
                    res = base
                    res.assignment = imp.assignment
                    extra = {
                        "surrogate_initial": imp.initial_cost,
                        "surrogate_final": imp.final_cost,
                        "moves_swap": imp.swaps,
                        "moves_block": imp.block_moves,
                        "moves_cycle": imp.cycle_moves,
                    }
                elif method == "mgc_pointer":
                    res, C = run_pointer()
                    if res is None:
                        status = "no_grid"
                        res = None
                elif method == "mgc_portfolio":
                    res, C = run_portfolio()
                else:
                    res, C = run_lp()
                dt = time.perf_counter() - t0
                if res is None:
                    rows.append(
                        dict(
                            method=method,
                            size=size,
                            puzzle_id=pid,
                            placement_acc=np.nan,
                            neighbor_h_acc=np.nan,
                            neighbor_v_acc=np.nan,
                            exact_solve=0,
                            runtime_s=dt,
                            status=status,
                        )
                    )
                    continue
                m = evaluate_prediction(res.assignment, g, R, Co)
                row = dict(
                    method=method,
                    size=size,
                    puzzle_id=pid,
                    placement_acc=m["placement_acc"],
                    neighbor_h_acc=m["neighbor_h_acc"],
                    neighbor_v_acc=m["neighbor_v_acc"],
                    exact_solve=m["exact_solve"],
                    runtime_s=dt,
                    status=getattr(res, "status", status),
                )
                row.update(extra)
                if method != "l1_bb":
                    if C is None:
                        C = mgc_matrices(puzzle.images, piece_ids=puzzle.piece_ids)
                    row["surrogate_pred"] = _surrogate(res.assignment, C, R, Co)
                    idx = {p: i for i, p in enumerate(C.piece_ids)}
                    true_assignment = {piece: slot for piece, slot in g.items()}
                    row["surrogate_true"] = _surrogate(true_assignment, C, R, Co)
                    true_cost = row["surrogate_true"]
                    row["regret"] = (
                        (row["surrogate_pred"] - true_cost) / true_cost
                        if true_cost > 0
                        else np.nan
                    )
                rows.append(row)
                out = PRED_DIR / method / f"{pid}.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(_pred_dict(res.assignment)), encoding="utf-8")
            except Exception as exc:  # keep going; record the failure
                dt = time.perf_counter() - t0
                rows.append(
                    dict(
                        method=method,
                        size=size,
                        puzzle_id=pid,
                        placement_acc=np.nan,
                        neighbor_h_acc=np.nan,
                        neighbor_v_acc=np.nan,
                        exact_solve=0,
                        runtime_s=dt,
                        status=f"error:{type(exc).__name__}",
                    )
                )

    df = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / "runs.csv", index=False)

    agg = (
        df.groupby(["method", "size"])
        .agg(
            n=("puzzle_id", "count"),
            placement=("placement_acc", "mean"),
            placement_std=("placement_acc", "std"),
            neighbor_h=("neighbor_h_acc", "mean"),
            neighbor_v=("neighbor_v_acc", "mean"),
            exact=("exact_solve", "sum"),
            runtime_mean=("runtime_s", "mean"),
            runtime_median=("runtime_s", "median"),
            no_grid=("status", lambda s: int((s == "no_grid").sum())),
        )
        .round(4)
    )
    agg.to_csv(RESULTS / "summary.csv")
    print(agg.to_string())
    print(f"\nwrote {RESULTS/'runs.csv'} ({len(df)} rows)")
    print("run experiments/summarize.py to regenerate results/summary.md")


if __name__ == "__main__":
    main()
