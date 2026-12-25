"""Representative reconstructions for the open-license extra set."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "open-license" / "generated"
RESULTS = ROOT / "results"
PRED = RESULTS / "extra" / "predictions" / "mgc_portfolio"
OUT = RESULTS / "extra" / "representative_reconstructions.png"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jigsaw.evaluate import load_ground_truth  # noqa: E402
from jigsaw.io import load_puzzle  # noqa: E402
from jigsaw.metrics import evaluate_prediction  # noqa: E402


def _pred(pid: str):
    data = json.loads((PRED / f"{pid}.json").read_text(encoding="utf-8"))
    return {int(k): tuple(v) for k, v in data.items()}


def _ref(puzzle):
    im = cv2.imread(str(DATA / puzzle.meta.reference_file), cv2.IMREAD_COLOR)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def _recon(puzzle, assignment):
    h, w = puzzle.piece_size
    rows, cols = puzzle.meta.rows, puzzle.meta.cols
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    idx = {p: i for i, p in enumerate(puzzle.piece_ids)}
    for pid, (r, c) in assignment.items():
        canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = puzzle.images[idx[pid]]
    return canvas


def main() -> None:
    picks = [
        ("92937_4x5", "Bellows · action / painting"),
        ("108501_6x8", "Dürer · print / line-art"),
        ("156283_8x10", "Watkins · photograph / landscape"),
    ]
    gt = load_ground_truth(DATA)
    fig, axes = plt.subplots(3, 2, figsize=(8.6, 12.4))
    for row, (pid, caption) in enumerate(picks):
        pz = load_puzzle(DATA, pid)
        pred = _pred(pid)
        m = evaluate_prediction(pred, gt[pid], pz.meta.rows, pz.meta.cols)
        axes[row, 0].imshow(_ref(pz))
        axes[row, 0].set_axis_off()
        axes[row, 0].set_title("Reference", fontsize=9.5)
        axes[row, 0].text(0.5, -0.04, f"{pz.meta.rows}×{pz.meta.cols} · {caption}",
                          transform=axes[row, 0].transAxes, ha="center", va="top", fontsize=7.5, color="#666666")
        axes[row, 1].imshow(_recon(pz, pred))
        axes[row, 1].set_axis_off()
        axes[row, 1].set_title("MGC portfolio · exact", fontsize=9.5)
        axes[row, 1].text(0.5, -0.04,
                          f"placement {m['placement_acc']:.2f} · neighbor {m['neighbor_h_acc']:.2f}/{m['neighbor_v_acc']:.2f}",
                          transform=axes[row, 1].transAxes, ha="center", va="top", fontsize=7.5, color="#666666")
    fig.suptitle("Representative reconstructions · open-license extra set (Cleveland CC0)",
                 x=0.02, ha="left", fontsize=12, fontweight="semibold", color="#191919")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
