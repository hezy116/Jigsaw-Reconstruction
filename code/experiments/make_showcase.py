"""Build lightweight web assets for showcase.html."""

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

ROOT = Path(__file__).resolve().parents[2]
ORIG = ROOT.parent / "project-data" / "02-jigsaw" / "generated"
EXTRA = ROOT / "data" / "open-license" / "generated"
RESULTS = ROOT / "results"
OUT = ROOT / "showcase" / "assets"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jigsaw.evaluate import load_ground_truth  # noqa: E402
from jigsaw.io import load_puzzle  # noqa: E402
from jigsaw.metrics import evaluate_prediction  # noqa: E402

GREEN = "#0a9a3a"
RED = "#d13c2f"


def _pred(path: Path):
    d = json.loads(path.read_text(encoding="utf-8"))
    return {int(k): tuple(v) for k, v in d.items()}


def _reconstruct(pz, assignment):
    h, w = pz.piece_size
    rows, cols = pz.meta.rows, pz.meta.cols
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    idx = {p: i for i, p in enumerate(pz.piece_ids)}
    for pid, (r, c) in assignment.items():
        canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = pz.images[idx[pid]]
    return canvas


def _reference(pz, root):
    im = cv2.imread(str(root / pz.meta.reference_file), cv2.IMREAD_COLOR)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def _save(img, path: Path, target=None):
    if target is not None:
        img = cv2.resize(img, target, interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


def _grid(ax, rows, cols, h, w):
    for c in range(1, cols):
        ax.axvline(c * w - 0.5, color="white", lw=0.7, alpha=0.85)
    for r in range(1, rows):
        ax.axhline(r * h - 0.5, color="white", lw=0.7, alpha=0.85)


def _edges(ax, assignment, gt, rows, cols, h, w):
    inv = {slot: pid for pid, slot in assignment.items()}
    for r in range(rows):
        for c in range(cols):
            p1 = inv.get((r, c))
            if p1 is None:
                continue
            if c + 1 < cols:
                p2 = inv.get((r, c + 1))
                ok = gt.get(p1) and gt.get(p2) and gt[p1][0] == gt[p2][0] and gt[p1][1] + 1 == gt[p2][1]
                ax.plot([(c + 1) * w - .5, (c + 1) * w - .5], [r * h, (r + 1) * h - 1],
                        color=GREEN if ok else RED, lw=1.8, solid_capstyle="butt", zorder=5)
            if r + 1 < rows:
                p2 = inv.get((r + 1, c))
                ok = gt.get(p1) and gt.get(p2) and gt[p1][0] + 1 == gt[p2][0] and gt[p1][1] == gt[p2][1]
                ax.plot([c * w, (c + 1) * w - 1], [(r + 1) * h - .5, (r + 1) * h - .5],
                        color=GREEN if ok else RED, lw=1.8, solid_capstyle="butt", zorder=5)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # 1) Interactive slider: 436525_4x5, shuffled pieces vs solved image.
    pz = load_puzzle(ORIG, "436525_4x5")
    rows, cols = pz.meta.rows, pz.meta.cols
    h, w = pz.piece_size
    gt = load_ground_truth(ORIG)["436525_4x5"]
    solved = _reconstruct(pz, gt)
    shuffled = np.zeros_like(solved)
    for k, img in enumerate(pz.images):
        r, c = divmod(k, cols)
        shuffled[r * h : (r + 1) * h, c * w : (c + 1) * w] = img
    _save(shuffled, OUT / "shuffled_436525_4x5.jpg", (1000, 1200))
    _save(solved, OUT / "solved_436525_4x5.jpg", (1000, 1200))

    # 2) Three representative reconstructions from the open-license extra set.
    gt_extra = load_ground_truth(EXTRA)
    picks = [("92937_4x5", "success_4x5.jpg"), ("108501_6x8", "success_6x8.jpg"), ("156283_8x10", "success_8x10.jpg")]
    for pid, name in picks:
        pz = load_puzzle(EXTRA, pid)
        pred = _pred(RESULTS / "extra" / "predictions" / "mgc_portfolio" / f"{pid}.json")
        img = _reconstruct(pz, pred)
        scale = min(1.0, 1200 / max(img.shape[:2]))
        target = (int(img.shape[1] * scale), int(img.shape[0] * scale))
        _save(img, OUT / name, target)
        m = evaluate_prediction(pred, gt_extra[pid], pz.meta.rows, pz.meta.cols)
        print(pid, m)

    # 3) One failure case, three panels: reference / MGC / learned.
    pid = "437189_6x8"
    pz = load_puzzle(ORIG, pid)
    gt = load_ground_truth(ORIG)[pid]
    ref = _reference(pz, ORIG)
    pred = _pred(RESULTS / "predictions" / "mgc_portfolio" / f"{pid}.json")
    learned = _pred(RESULTS / "learned_oof_predictions" / f"{pid}.json")
    m = evaluate_prediction(pred, gt, pz.meta.rows, pz.meta.cols)
    ml = evaluate_prediction(learned, gt, pz.meta.rows, pz.meta.cols)
    rec = _reconstruct(pz, pred)
    rec_l = _reconstruct(pz, learned)
    h, w = pz.piece_size
    rows, cols = pz.meta.rows, pz.meta.cols

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.0))
    axes[0].imshow(ref)
    axes[0].set_axis_off()
    axes[0].set_title("Reference", fontsize=10, color="#191919")
    axes[0].text(.5, -.05, f"{rows}×{cols} · {pz.n_pieces} pieces", transform=axes[0].transAxes,
                 ha="center", va="top", fontsize=8, color="#666666")

    axes[1].imshow(rec)
    _grid(axes[1], rows, cols, h, w)
    _edges(axes[1], pred, gt, rows, cols, h, w)
    axes[1].set_axis_off()
    axes[1].set_title("MGC portfolio", fontsize=10, color="#191919")
    axes[1].text(.5, -.05,
                 f"placement {m['placement_acc']:.2f} · neighbor {m['neighbor_h_acc']:.2f}/{m['neighbor_v_acc']:.2f}",
                 transform=axes[1].transAxes, ha="center", va="top", fontsize=8, color="#666666")

    axes[2].imshow(rec_l)
    axes[2].set_axis_off()
    axes[2].set_title("Learned OOF · exact", fontsize=10, color="#191919")
    axes[2].text(.5, -.05,
                 f"placement {ml['placement_acc']:.2f} · neighbor {ml['neighbor_h_acc']:.2f}/{ml['neighbor_v_acc']:.2f} · exact=1",
                 transform=axes[2].transAxes, ha="center", va="top", fontsize=8, color="#666666")
    fig.legend(handles=[
        Line2D([0], [0], color=GREEN, lw=2.2, label="true neighbour preserved"),
        Line2D([0], [0], color=RED, lw=2.2, label="broken neighbour"),
    ], loc="lower center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(.5, .01))
    fig.tight_layout(rect=(0, .06, 1, 1))
    out = OUT / "failure_437189.jpg"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white", pil_kwargs={"quality": 90})
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
