"""Evaluator-only utilities.

This is the ONLY module allowed to read ``ground_truth.csv`` and
``references/``. Solver code must not import it.
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from .io import DEFAULT_DATA_ROOT, PuzzleMeta, load_manifest, parse_piece_id
from .metrics import evaluate_prediction, exact_solve, neighbor_accuracy, placement_accuracy


def load_ground_truth(
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, dict[int, tuple[int, int]]]:
    """Return ``{puzzle_id: {piece_id: (row, col)}}``."""
    path = Path(data_root) / "ground_truth.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing ground_truth.csv: {path}")
    out: dict[str, dict[int, tuple[int, int]]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["puzzle_id"]
            piece = parse_piece_id(row["piece_file"])
            out.setdefault(pid, {})[piece] = (int(row["row"]), int(row["col"]))
    return out


def load_object_ids(data_root: str | Path = DEFAULT_DATA_ROOT) -> dict[str, str]:
    return {pid: meta.object_id for pid, meta in load_manifest(data_root).items()}


def oracle_prediction(gt: dict[int, tuple[int, int]]) -> dict[int, tuple[int, int]]:
    return dict(gt)


def random_prediction(
    piece_ids: list[int], rows: int, cols: int, seed: int = 0
) -> dict[int, tuple[int, int]]:
    rng = np.random.default_rng(seed)
    slots = [(r, c) for r in range(rows) for c in range(cols)]
    perm = rng.permutation(len(slots))
    return {pid: slots[int(perm[i])] for i, pid in enumerate(piece_ids)}


def evaluate_one(
    pred: dict[int, tuple[int, int]],
    gt: dict[int, tuple[int, int]],
    meta: PuzzleMeta,
) -> dict:
    return evaluate_prediction(pred, gt, meta.rows, meta.cols)


def check_tiling(
    data_root: str | Path,
    puzzle_id: str,
    manifest: dict[str, PuzzleMeta] | None = None,
) -> dict:
    """Rebuild the reference from pieces + ground truth; verify pixel equality.

    This is an evaluator-side sanity check, not part of the solver.
    """
    data_root = Path(data_root)
    manifest = manifest or load_manifest(data_root)
    meta = manifest[puzzle_id]
    gt = load_ground_truth(data_root)[puzzle_id]
    ref_path = data_root / (meta.reference_file or f"references/{meta.object_id}.png")
    ref = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
    if ref is None:
        raise OSError(f"cannot read reference {ref_path}")
    canvas = np.zeros_like(ref)
    piece_dir = data_root / "puzzles" / puzzle_id / "pieces"
    for path in sorted(piece_dir.glob("*.png"), key=lambda p: parse_piece_id(p.name)):
        pid = parse_piece_id(path.name)
        r, c = gt[pid]
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = img
    diff = np.abs(canvas.astype(np.int16) - ref.astype(np.int16))
    return {
        "equal": bool(np.array_equal(canvas, ref)),
        "mae": float(diff.mean()),
        "max": int(diff.max()),
    }
