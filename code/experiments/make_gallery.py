"""Visual gallery: the puzzle problem, successes, and failures.

Run from jigsaw-project/code:
    python experiments/make_gallery.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = RESULTS / "gallery"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jigsaw.evaluate import load_ground_truth  # noqa: E402
from jigsaw.io import DEFAULT_DATA_ROOT, load_puzzle  # noqa: E402
from jigsaw.metrics import evaluate_prediction  # noqa: E402

GREEN = "#0aac23"
RED = "#dc3c3d"
INK = "#191919"
MUTED = "#666666"
GRID = "#ffffff"


def _pred(path: Path) -> dict[int, tuple[int, int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(k): tuple(v) for k, v in data.items()}


def _reconstruct(puzzle, assignment: dict[int, tuple[int, int]]) -> np.ndarray:
    h, w = puzzle.piece_size
    rows, cols = puzzle.meta.rows, puzzle.meta.cols
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    idx = {pid: i for i, pid in enumerate(puzzle.piece_ids)}
    for pid, (r, c) in assignment.items():
        canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = puzzle.images[idx[pid]]
    return canvas


def _reference(puzzle) -> np.ndarray:
    ref = cv2.imread(str(Path(DEFAULT_DATA_ROOT) / puzzle.meta.reference_file), cv2.IMREAD_COLOR)
    return cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)


def _grid(ax, rows: int, cols: int, h: int, w: int) -> None:
    for c in range(1, cols):
        ax.axvline(c * w - 0.5, color=GRID, lw=0.55, alpha=0.8)
    for r in range(1, rows):
        ax.axhline(r * h - 0.5, color=GRID, lw=0.55, alpha=0.8)


def _edges(ax, assignment: dict[int, tuple[int, int]], gt, rows: int, cols: int, h: int, w: int) -> None:
    inv = {slot: pid for pid, slot in assignment.items()}
    for r in range(rows):
        for c in range(cols):
            p1 = inv.get((r, c))
            if p1 is None:
                continue
            if c + 1 < cols:
                p2 = inv.get((r, c + 1))
                ok = p2 is not None and gt.get(p1) is not None and gt.get(p2) is not None and \
                     gt[p1][0] == gt[p2][0] and gt[p1][1] + 1 == gt[p2][1]
                ax.plot([(c + 1) * w - 0.5, (c + 1) * w - 0.5], [r * h, (r + 1) * h - 1],
                        color=GREEN if ok else RED, lw=1.6, solid_capstyle="butt", zorder=5)
            if r + 1 < rows:
                p2 = inv.get((r + 1, c))
                ok = p2 is not None and gt.get(p1) is not None and gt.get(p2) is not None and \
                     gt[p1][0] + 1 == gt[p2][0] and gt[p1][1] == gt[p2][1]
                ax.plot([c * w, (c + 1) * w - 1], [(r + 1) * h - 0.5, (r + 1) * h - 0.5],
                        color=GREEN if ok else RED, lw=1.6, solid_capstyle="butt", zorder=5)


def _panel(ax, img, title: str, subtitle: str | None = None):
    ax.imshow(img)
    ax.set_axis_off()
    ax.set_title(title, fontsize=9.5, color=INK, pad=4)
    if subtitle:
        ax.text(0.5, -0.04, subtitle, transform=ax.transAxes, ha="center", va="top",
                fontsize=7.5, color=MUTED)


def _save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def problem_overview() -> None:
    pid = "435617_4x5"
    puzzle = load_puzzle(DEFAULT_DATA_ROOT, pid)
    gt = load_ground_truth(DEFAULT_DATA_ROOT)[pid]
    h, w = puzzle.piece_size
    rows, cols = puzzle.meta.rows, puzzle.meta.cols
    ref = _reference(puzzle)

    # Piece montage: shuffled file order, thumbnails with ids.
    thumb_w, thumb_h = 120, int(120 * h / w)
    pad, label_h = 8, 18
    n = len(puzzle.piece_ids)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    mh = nrows * (thumb_h + label_h + pad) + pad
    mw = ncols * (thumb_w + pad) + pad
    montage = np.full((mh, mw, 3), 255, dtype=np.uint8)
    for k, (pid_, img) in enumerate(zip(puzzle.piece_ids, puzzle.images)):
        r, c = divmod(k, ncols)
        thumb = cv2.resize(img, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        y = pad + r * (thumb_h + label_h + pad)
        x = pad + c * (thumb_w + pad)
        montage[y : y + thumb_h, x : x + thumb_w] = thumb
        cv2.rectangle(montage, (x, y), (x + thumb_w - 1, y + thumb_h - 1), (180, 180, 180), 1)
        cv2.putText(montage, f"p{pid_:02d}", (x + 2, y + thumb_h + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (30, 30, 30), 1, cv2.LINE_AA)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0), gridspec_kw={"width_ratios": [1.0, 1.25]})
    axes[0].imshow(ref)
    _grid(axes[0], rows, cols, h, w)
    axes[0].set_axis_off()
    axes[0].set_title(f"Reference · grid {rows}×{cols} · {n} pieces", fontsize=10, color=INK)
    axes[1].imshow(montage)
    axes[1].set_axis_off()
    axes[1].set_title("What the solver sees · shuffled PNGs, no coordinates", fontsize=10, color=INK)
    fig.suptitle("The problem: equal crops, original orientation, unknown order",
                 x=0.02, ha="left", fontsize=12, fontweight="semibold", color=INK)
    fig.text(0.02, 0.92,
             "Piece files are named by shuffle order. The solver gets only these images + the grid size; "
             "the reference and row/col are hidden.",
             fontsize=8.2, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save(fig, "problem_overview.png")


def content_strata() -> None:
    picks = [
        ("436525", "detail-rich", "edge=0.68 · flat=0.06"),
        ("435617", "medium", "edge=0.31 · flat=0.29"),
        ("437328", "flat/dark", "edge=0.12 · flat=0.40"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2))
    for ax, (obj, label, stats) in zip(axes, picks):
        ref = cv2.imread(str(Path(DEFAULT_DATA_ROOT) / "references" / f"{obj}.png"), cv2.IMREAD_COLOR)
        ref = cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)
        _panel(ax, ref, f"{label}", stats)
    fig.suptitle("Content matters: detail vs flat/frame regions",
                 x=0.02, ha="left", fontsize=12, fontweight="semibold", color=INK)
    fig.text(0.02, 0.91, "Flat/frame seams have many near-ties; detail-rich seams are usually unambiguous.",
             fontsize=8.2, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save(fig, "content_strata.png")


def success_examples() -> None:
    picks = ["436525_4x5", "435617_6x8", "435688_8x10"]
    gt_all = load_ground_truth(DEFAULT_DATA_ROOT)
    fig, axes = plt.subplots(3, 2, figsize=(8.4, 12.0))
    for row, pid in enumerate(picks):
        puzzle = load_puzzle(DEFAULT_DATA_ROOT, pid)
        ref = _reference(puzzle)
        pred = _pred(RESULTS / "predictions" / "mgc_portfolio" / f"{pid}.json")
        m = evaluate_prediction(pred, gt_all[pid], puzzle.meta.rows, puzzle.meta.cols)
        rec = _reconstruct(puzzle, pred)
        _panel(axes[row, 0], ref, "Reference", f"{puzzle.meta.rows}×{puzzle.meta.cols} · {puzzle.n_pieces} pieces")
        _panel(axes[row, 1], rec, "MGC portfolio · exact",
               f"placement {m['placement_acc']:.2f} · neighbor {m['neighbor_h_acc']:.2f}/{m['neighbor_v_acc']:.2f}")
    fig.suptitle("Correct reconstructions (one per grid size)",
                 x=0.02, ha="left", fontsize=12, fontweight="semibold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, "success_examples.png")


def failure_examples() -> None:
    failures = [
        "437189_6x8",
        "435617_8x10",
        "436879_8x10",
        "437273_8x10",
    ]
    gt_all = load_ground_truth(DEFAULT_DATA_ROOT)
    fig, axes = plt.subplots(4, 4, figsize=(13.2, 13.0))
    for row, pid in enumerate(failures):
        puzzle = load_puzzle(DEFAULT_DATA_ROOT, pid)
        gt = gt_all[pid]
        ref = _reference(puzzle)
        pred = _pred(RESULTS / "predictions" / "mgc_portfolio" / f"{pid}.json")
        learned = _pred(RESULTS / "learned_oof_predictions" / f"{pid}.json")
        m = evaluate_prediction(pred, gt, puzzle.meta.rows, puzzle.meta.cols)
        ml = evaluate_prediction(learned, gt, puzzle.meta.rows, puzzle.meta.cols)
        rec = _reconstruct(puzzle, pred)
        rec_l = _reconstruct(puzzle, learned)
        h, w = puzzle.piece_size
        rows, cols = puzzle.meta.rows, puzzle.meta.cols

        _panel(axes[row, 0], ref, "Reference", f"{rows}×{cols} · {puzzle.n_pieces} pieces")
        ax = axes[row, 1]
        ax.imshow(rec)
        _grid(ax, rows, cols, h, w)
        ax.set_axis_off()
        ax.set_title("MGC portfolio", fontsize=9.5, color=INK)
        ax.text(0.5, -0.04, f"placement {m['placement_acc']:.2f} · neighbor {m['neighbor_h_acc']:.2f}/{m['neighbor_v_acc']:.2f} · exact=0",
                transform=ax.transAxes, ha="center", va="top", fontsize=7.4, color=MUTED)

        ax = axes[row, 2]
        ax.imshow(rec)
        _grid(ax, rows, cols, h, w)
        _edges(ax, pred, gt, rows, cols, h, w)
        ax.set_axis_off()
        ax.set_title("Neighbor edges", fontsize=9.5, color=INK)
        ax.text(0.5, -0.04, "green = true neighbour preserved · red = broken",
                transform=ax.transAxes, ha="center", va="top", fontsize=7.2, color=MUTED)

        _panel(axes[row, 3], rec_l, "Learned OOF · exact",
               f"placement {ml['placement_acc']:.2f} · neighbor {ml['neighbor_h_acc']:.2f}/{ml['neighbor_v_acc']:.2f} · exact=1")

    fig.suptitle("Failure cases: relative structure is mostly right, absolute position is wrong",
                 x=0.02, y=0.985, ha="left", fontsize=12, fontweight="semibold", color=INK)
    fig.text(0.02, 0.958,
             "The 4 MGC portfolio failures are medium/flat-dark images. Red seams show a cyclic column shift; "
             "learned OOF resolves the same puzzles.",
             fontsize=8.0, color=MUTED, ha="left", va="top")
    fig.legend(
        handles=[
            Line2D([0], [0], color=GREEN, lw=2, label="true neighbour preserved"),
            Line2D([0], [0], color=RED, lw=2, label="broken neighbour"),
        ],
        loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.005),
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.05, wspace=0.06, hspace=0.22)
    _save(fig, "failure_examples.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    problem_overview()
    content_strata()
    success_examples()
    failure_examples()
    print(f"wrote gallery to {OUT}")


if __name__ == "__main__":
    main()
