"""Command line interface for the jigsaw solver.

Examples (from ``jigsaw-project/code``)::

    python -m jigsaw.cli solve --puzzle 435617_4x5 --method mgc_portfolio
    python -m jigsaw.cli run-suite --methods mgc_bb,mgc_portfolio --out ../results/cli
    python -m jigsaw.cli train --model ../results/learned_model.joblib
    python -m jigsaw.cli solve --puzzle 435617_8x10 --method learned \
        --model ../results/learned_model.joblib

The solver commands never read ground truth or reference images.  ``train`` and
``eval`` are the only commands that touch ground truth.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .assemble import assemble, assemble_pointer, solve_portfolio
from .compat import l1_matrices, mgc_matrices
from .evaluate import load_ground_truth, load_object_ids
from .generator import generate_puzzle
from .improve import local_search
from .io import DEFAULT_DATA_ROOT, list_puzzles, load_puzzle
from .learned import extract_features, fuse, load_model, predict_bundle, save_model, train_model
from .lp_solver import solve_lp
from .metrics import evaluate_prediction, is_bijection

MGC_METHODS = {"mgc_bb", "mgc_bb_repair", "mgc_pointer", "mgc_portfolio", "lp", "learned"}


def _compat(puzzle, method: str):
    if method == "l1_bb":
        return l1_matrices(puzzle.images, piece_ids=puzzle.piece_ids)
    return mgc_matrices(puzzle.images, piece_ids=puzzle.piece_ids)


def _solve(
    puzzle,
    C,
    method: str,
    *,
    model=None,
    alpha: float = 0.0,
):
    if method == "l1_bb":
        return assemble(C, puzzle.meta.rows, puzzle.meta.cols)
    if method == "mgc_bb":
        return assemble(C, puzzle.meta.rows, puzzle.meta.cols)
    if method == "mgc_bb_repair":
        base = assemble(C, puzzle.meta.rows, puzzle.meta.cols)
        imp = local_search(
            base.assignment, C, puzzle.meta.rows, puzzle.meta.cols
        )
        base.assignment = imp.assignment
        base.status = "ok"
        return base
    if method == "mgc_pointer":
        res = assemble_pointer(C, puzzle.meta.rows, puzzle.meta.cols)
        if res is None:
            raise RuntimeError("strict pointer assembly found no consistent grid")
        return res
    if method == "mgc_portfolio":
        return solve_portfolio(C, puzzle.meta.rows, puzzle.meta.cols)
    if method == "lp":
        return solve_lp(C, puzzle.meta.rows, puzzle.meta.cols)
    if method == "learned":
        if model is None:
            raise ValueError("--model is required for method=learned")
        bundle = extract_features(
            puzzle.images,
            C,
            None,
            puzzle.meta.rows,
            puzzle.meta.cols,
        )
        LH, LV = predict_bundle(model, bundle)
        Cf = fuse(C, LH, LV, alpha)
        return assemble(Cf, puzzle.meta.rows, puzzle.meta.cols)
    raise ValueError(f"unknown method {method!r}")


def _pred_json(assignment: dict[int, tuple[int, int]]) -> dict[str, list[int]]:
    return {str(pid): [int(r), int(c)] for pid, (r, c) in assignment.items()}


def _render(puzzle, assignment, out_path: Path) -> None:
    h, w = puzzle.piece_size
    rows, cols = puzzle.meta.rows, puzzle.meta.cols
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    idx = {pid: i for i, pid in enumerate(puzzle.piece_ids)}
    for pid, (r, c) in assignment.items():
        canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = puzzle.images[idx[pid]]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def cmd_solve(args) -> None:
    puzzle = load_puzzle(args.data_root, args.puzzle)
    C = _compat(puzzle, args.method)
    model = load_model(args.model) if args.model and args.method == "learned" else None
    t0 = time.perf_counter()
    res = _solve(puzzle, C, args.method, model=model, alpha=args.alpha)
    dt = time.perf_counter() - t0
    out = Path(args.out)
    if out.suffix.lower() == ".json":
        path = out
    else:
        path = out / f"{args.puzzle}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_pred_json(res.assignment)), encoding="utf-8")
    if args.render:
        _render(puzzle, res.assignment, path.with_suffix(".png"))
    print(
        json.dumps(
            {
                "puzzle": args.puzzle,
                "method": args.method,
                "status": getattr(res, "status", "ok"),
                "runtime_s": round(dt, 4),
                "prediction": str(path),
            },
            indent=2,
        )
    )


def cmd_generate(args) -> None:
    rows, cols = (int(x) for x in args.grid.lower().split("x"))
    manifest = generate_puzzle(
        args.image,
        rows,
        cols,
        args.out,
        seed=args.seed,
        save_reference=not args.no_reference,
    )
    print(
        json.dumps(
            {
                "puzzle_id": manifest["puzzle_id"],
                "grid": manifest["grid"],
                "piece_size": manifest["piece_size"],
                "out": str(Path(args.out) / "puzzles" / manifest["puzzle_id"]),
                "n_pieces": len(manifest["pieces"]),
            },
            indent=2,
        )
    )


def cmd_train(args) -> None:
    gt = load_ground_truth(args.data_root)
    bundles = {}
    for pid in list_puzzles(args.data_root):
        puzzle = load_puzzle(args.data_root, pid)
        C = mgc_matrices(puzzle.images, piece_ids=puzzle.piece_ids)
        bundles[pid] = extract_features(
            puzzle.images, C, gt[pid], puzzle.meta.rows, puzzle.meta.cols
        )
    model = train_model(bundles, sorted(bundles), seed=args.seed)
    out = Path(args.model)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_model(model, out)
    meta = {
        "model": str(out),
        "n_puzzles": len(bundles),
        "n_objects": len({p.split("_")[0] for p in bundles}),
        "seed": args.seed,
        "note": "trained on all course puzzles; reported metrics must use grouped OOF",
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


def _read_predictions(path: Path) -> dict[str, dict[int, tuple[int, int]]]:
    if path.is_dir():
        out = {}
        for f in sorted(path.glob("*.json")):
            data = json.loads(f.read_text(encoding="utf-8"))
            out[f.stem] = {int(k): tuple(v) for k, v in data.items()}
        return out
    data = json.loads(path.read_text(encoding="utf-8"))
    return {path.stem: {int(k): tuple(v) for k, v in data.items()}}


def cmd_eval(args) -> None:
    gt = load_ground_truth(args.data_root)
    preds = _read_predictions(Path(args.pred))
    object_ids = load_object_ids(args.data_root)
    rows = []
    for pid, pred in preds.items():
        if pid not in gt:
            continue
        puzzle = load_puzzle(args.data_root, pid, load_images=False)
        m = evaluate_prediction(pred, gt[pid], puzzle.meta.rows, puzzle.meta.cols)
        m.update(
            puzzle_id=pid,
            object_id=object_ids[pid],
            size=f"{puzzle.meta.rows}x{puzzle.meta.cols}",
        )
        rows.append(m)
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(
        df.groupby("size")[
            ["placement_acc", "neighbor_h_acc", "neighbor_v_acc", "exact_solve"]
        ]
        .mean()
        .round(4)
        .to_string()
    )
    print(f"\nwrote {out}")


def cmd_oracle(args) -> None:
    gt = load_ground_truth(args.data_root)
    rows = []
    rng = np.random.default_rng(args.seed)
    for pid in list_puzzles(args.data_root):
        puzzle = load_puzzle(args.data_root, pid, load_images=False)
        n = puzzle.n_pieces
        oracle = {p: slot for p, slot in gt[pid].items()}
        m = evaluate_prediction(oracle, gt[pid], puzzle.meta.rows, puzzle.meta.cols)
        m.update(puzzle_id=pid, method="oracle")
        rows.append(m)
        # random baseline averaged over a few seeds
        accs = []
        for _ in range(args.random_repeats):
            slots = [(r, c) for r in range(puzzle.meta.rows) for c in range(puzzle.meta.cols)]
            perm = rng.permutation(len(slots))
            pred = {pid_: slots[int(perm[i])] for i, pid_ in enumerate(puzzle.piece_ids)}
            accs.append(evaluate_prediction(pred, gt[pid], puzzle.meta.rows, puzzle.meta.cols))
        m = {
            k: float(np.mean([a[k] for a in accs]))
            for k in ["placement_acc", "neighbor_h_acc", "neighbor_v_acc", "exact_solve"]
        }
        m.update(puzzle_id=pid, method="random")
        rows.append(m)
    df = pd.DataFrame(rows)
    print(df.groupby("method")[["placement_acc", "neighbor_h_acc", "neighbor_v_acc", "exact_solve"]].mean().round(4).to_string())


def cmd_run_suite(args) -> None:
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    gt = load_ground_truth(args.data_root)
    object_ids = load_object_ids(args.data_root)
    pids = list_puzzles(args.data_root)
    if args.size:
        sizes = {tuple(int(x) for x in s.split("x")) for s in args.size.split(",")}
        pids = [p for p in pids if load_puzzle(args.data_root, p, load_images=False).meta.shape in sizes]
    model = load_model(args.model) if args.model else None
    out_root = Path(args.out)
    pred_root = out_root / "predictions"
    rows = []
    for pid in pids:
        puzzle = load_puzzle(args.data_root, pid)
        g = gt[pid]
        for method in methods:
            t0 = time.perf_counter()
            try:
                C = _compat(puzzle, method)
                res = _solve(puzzle, C, method, model=model, alpha=args.alpha)
                dt = time.perf_counter() - t0
                m = evaluate_prediction(res.assignment, g, puzzle.meta.rows, puzzle.meta.cols)
                row = dict(
                    method=method,
                    size=f"{puzzle.meta.rows}x{puzzle.meta.cols}",
                    puzzle_id=pid,
                    object_id=object_ids[pid],
                    placement_acc=m["placement_acc"],
                    neighbor_h_acc=m["neighbor_h_acc"],
                    neighbor_v_acc=m["neighbor_v_acc"],
                    exact_solve=m["exact_solve"],
                    runtime_s=dt,
                    status=getattr(res, "status", "ok"),
                )
                pred_path = pred_root / method / f"{pid}.json"
                pred_path.parent.mkdir(parents=True, exist_ok=True)
                pred_path.write_text(json.dumps(_pred_json(res.assignment)), encoding="utf-8")
                rows.append(row)
            except Exception as exc:  # noqa: BLE001
                rows.append(
                    dict(
                        method=method,
                        size=f"{puzzle.meta.rows}x{puzzle.meta.cols}",
                        puzzle_id=pid,
                        object_id=object_ids[pid],
                        placement_acc=np.nan,
                        neighbor_h_acc=np.nan,
                        neighbor_v_acc=np.nan,
                        exact_solve=0,
                        runtime_s=time.perf_counter() - t0,
                        status=f"error:{type(exc).__name__}",
                    )
                )
    df = pd.DataFrame(rows)
    out_root.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_root / "runs.csv", index=False)
    agg = (
        df.groupby(["method", "size"])
        .agg(
            n=("puzzle_id", "count"),
            placement=("placement_acc", "mean"),
            neighbor_h=("neighbor_h_acc", "mean"),
            neighbor_v=("neighbor_v_acc", "mean"),
            exact=("exact_solve", "sum"),
            runtime_median_s=("runtime_s", "median"),
        )
        .round(4)
    )
    agg.to_csv(out_root / "summary.csv")
    print(agg.to_string())
    print(f"\nwrote {out_root/'runs.csv'}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Type-1 jigsaw solver")
    p.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("solve", help="solve one puzzle")
    s.add_argument("--puzzle", required=True)
    s.add_argument(
        "--method",
        default="mgc_portfolio",
        choices=["l1_bb", "mgc_bb", "mgc_bb_repair", "mgc_pointer", "mgc_portfolio", "lp", "learned"],
    )
    s.add_argument("--out", default="results/predictions")
    s.add_argument("--model", default=None)
    s.add_argument("--alpha", type=float, default=0.0)
    s.add_argument("--render", action="store_true")
    s.set_defaults(func=cmd_solve)

    g = sub.add_parser("generate", help="generate a reproducible puzzle")
    g.add_argument("--image", required=True)
    g.add_argument("--grid", default="4x5", help="ROWSxCOLS, e.g. 4x5")
    g.add_argument("--out", default="results/generated")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--no-reference", action="store_true")
    g.set_defaults(func=cmd_generate)

    t = sub.add_parser("train", help="train the learned seam model on all puzzles")
    t.add_argument("--model", default="results/learned_model.joblib")
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("eval", help="evaluate prediction JSON files")
    e.add_argument("--pred", required=True)
    e.add_argument("--out", default="results/eval.csv")
    e.set_defaults(func=cmd_eval)

    o = sub.add_parser("oracle", help="oracle and random calibration")
    o.add_argument("--seed", type=int, default=0)
    o.add_argument("--random-repeats", type=int, default=10)
    o.set_defaults(func=cmd_oracle)

    r = sub.add_parser("run-suite", help="run methods on multiple puzzles")
    r.add_argument("--methods", default="mgc_bb,mgc_portfolio")
    r.add_argument("--size", default=None, help="comma separated e.g. 4x5,6x8")
    r.add_argument("--out", default="results/cli")
    r.add_argument("--model", default=None)
    r.add_argument("--alpha", type=float, default=0.0)
    r.set_defaults(func=cmd_run_suite)
    return p


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
