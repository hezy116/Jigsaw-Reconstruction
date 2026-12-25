"""Per-method clean failure sheets (no red/green edge overlays).

Outputs:
  results/stress_failures/<suite>/<method>/sheet.png
  results/stress_failures/<suite>/<method>/<pid>_pred.png
  results/stress_failures/<suite>/<method>/README.md
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "stress"
RESULTS = ROOT / "results"
OUT = RESULTS / "stress_failures"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jigsaw.evaluate import load_ground_truth  # noqa: E402
from jigsaw.io import load_manifest, load_puzzle  # noqa: E402
from jigsaw.metrics import evaluate_prediction  # noqa: E402


def _pred(path: Path):
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    return {int(k): tuple(v) for k, v in d.items()}


def _reconstruct(pz, assignment):
    h, w = pz.piece_size
    rows, cols = pz.meta.rows, pz.meta.cols
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    idx = {p: i for i, p in enumerate(pz.piece_ids)}
    for pid, (r, c) in assignment.items():
        if pid in idx:
            canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = pz.images[idx[pid]]
    return canvas


def _reference(data_root: Path, manifest, pid: str):
    ref_path = data_root / (manifest[pid].reference_file or "")
    if ref_path.is_file():
        im = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
        if im is not None:
            return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return None


def _select_cases(fails: pd.DataFrame, max_n: int) -> pd.DataFrame:
    # prefer one failure per grid size first, then fill by size/puzzle id
    picked_idx = []
    for size in sorted(fails["size"].unique()):
        sub = fails[fails["size"] == size].sort_values("puzzle_id")
        if len(sub):
            picked_idx.append(sub.index[0])
    for idx in fails.sort_values(["size", "puzzle_id"]).index:
        if len(picked_idx) >= max_n:
            break
        if idx not in picked_idx:
            picked_idx.append(idx)
    return fails.loc[picked_idx[:max_n]]


def render_suite(suite: str, method: str, data_root: Path, runs_path: Path, pred_root: Path, pred_layout: str, suite_filter: str | None, max_n: int = 4) -> None:
    runs = pd.read_csv(runs_path)
    if "method" in runs.columns:
        runs = runs[runs["method"] == method]
    if suite_filter and "suite" in runs.columns:
        runs = runs[runs["suite"] == suite_filter]
    fails = runs[runs["exact_solve"] == 0]
    if fails.empty:
        print(f"skip {suite}/{method}: no failures")
        return
    fails = _select_cases(fails, max_n)
    manifest = load_manifest(data_root)
    gt_all = load_ground_truth(data_root)
    out_dir = OUT / suite / method
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = len(fails)
    fig, axes = plt.subplots(rows, 2, figsize=(8.6, 3.25 * rows + 0.5), squeeze=False)
    dir_lines = [f"# {suite} · {method}", "",
                 "Left: reference layout (clean). Right: failed prediction (clean, **no red/green edge lines**).", "",
                 "| puzzle | size | placement | neighbor h/v | image |", "|---|---|---|---|---|"]
    for r_i, (_, row) in enumerate(fails.iterrows()):
        pid = str(row["puzzle_id"])
        pz = load_puzzle(data_root, pid)
        gt = gt_all[pid]
        R, C = pz.meta.rows, pz.meta.cols
        ppath = (pred_root / method / f"{pid}.json") if pred_layout == "method" else (pred_root / f"{pid}.json")
        assignment = _pred(ppath)
        m = evaluate_prediction(assignment or {}, gt, R, C)
        ref = _reference(data_root, manifest, pid)
        ax0, ax1 = axes[r_i, 0], axes[r_i, 1]
        if ref is not None:
            ax0.imshow(ref)
        else:
            ax0.text(.5, .5, "no reference", ha="center", va="center", transform=ax0.transAxes)
        ax0.set_axis_off()
        ax0.set_title("Reference (correct layout)" if r_i == 0 else f"{pid} · {R}×{C}", fontsize=8.8)
        if assignment is not None:
            rec = _reconstruct(pz, assignment)
            ax1.imshow(rec)
            scale = min(1.0, 900 / max(rec.shape[:2]))
            if scale < 1.0:
                rec_small = cv2.resize(rec, (int(rec.shape[1] * scale), int(rec.shape[0] * scale)), interpolation=cv2.INTER_AREA)
            else:
                rec_small = rec
            cv2.imwrite(str(out_dir / f"{pid}_pred.jpg"), cv2.cvtColor(rec_small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
            ax1.set_title(
                f"Failed prediction (clean) · placement {m['placement_acc']:.2f} · neighbor {m['neighbor_h_acc']:.2f}/{m['neighbor_v_acc']:.2f}"
                if r_i == 0 else f"{pid} · placement {m['placement_acc']:.2f} · neighbor {m['neighbor_h_acc']:.2f}/{m['neighbor_v_acc']:.2f}",
                fontsize=8.2,
            )
        else:
            ax1.text(.5, .5, "no prediction", ha="center", va="center", transform=ax1.transAxes)
            ax1.set_title("Prediction missing", fontsize=8.8)
        ax1.set_axis_off()
        dir_lines.append(
            f"| {pid} | {R}×{C} | {m['placement_acc']:.2f} | {m['neighbor_h_acc']:.2f}/{m['neighbor_v_acc']:.2f} | [{pid}_pred.jpg]({pid}_pred.jpg) |"
        )
    fig.suptitle(f"{suite} · {method} · failed examples (clean prediction)", x=.02, ha="left", fontsize=11.5, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(out_dir / "sheet.jpg", dpi=120, bbox_inches="tight", facecolor="white", pil_kwargs={"quality": 84})
    plt.close(fig)
    (out_dir / "README.md").write_text("\n".join(dir_lines) + "\n", encoding="utf-8")
    print(f"wrote {out_dir}/sheet.jpg ({len(fails)} cases)")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # remove old 3-panel dirs from previous version
    for old in ["severe_learned", "severe_mgc_portfolio", "repeated_learned", "large_learned"]:
        shutil.rmtree(OUT / old, ignore_errors=True)

    specs = [
        # suite, method, data_root, runs, pred_root, pred_layout, suite_filter
        ("severe", "mgc_bb", DATA / "corruptions/severe", RESULTS / "stress/corruptions/severe/runs.csv", RESULTS / "stress/corruptions/severe/predictions", "method", None),
        ("severe", "mgc_portfolio", DATA / "corruptions/severe", RESULTS / "stress/corruptions/severe/runs.csv", RESULTS / "stress/corruptions/severe/predictions", "method", None),
        ("severe", "learned", DATA / "corruptions/severe", RESULTS / "stress/corruptions/severe/runs.csv", RESULTS / "stress/corruptions/severe/predictions", "method", None),
        ("severe", "robust_ensemble_portfolio", DATA / "corruptions/severe", RESULTS / "stress_robust/ensemble_portfolio_severe_runs.csv", RESULTS / "stress_robust/ensemble_predictions/corruptions/severe", "direct", "corruptions/severe"),
        ("repeated", "mgc_bb", DATA / "repeated", RESULTS / "stress/repeated/runs.csv", RESULTS / "stress/repeated/predictions", "method", None),
        ("repeated", "mgc_portfolio", DATA / "repeated", RESULTS / "stress/repeated/runs.csv", RESULTS / "stress/repeated/predictions", "method", None),
        ("repeated", "learned", DATA / "repeated", RESULTS / "stress/repeated/runs.csv", RESULTS / "stress/repeated/predictions", "method", None),
        ("large", "mgc_bb", DATA / "large", RESULTS / "stress/large/runs.csv", RESULTS / "stress/large/predictions", "method", None),
        ("large", "mgc_portfolio", DATA / "large", RESULTS / "stress/large/runs.csv", RESULTS / "stress/large/predictions", "method", None),
        ("large", "learned", DATA / "large", RESULTS / "stress/large/runs.csv", RESULTS / "stress/large/predictions", "method", None),
    ]
    for spec in specs:
        render_suite(*spec)
    index = ["# Stress failure sheets", "",
             "Per-method sheets: columns are **Reference (clean)** and **Failed prediction (clean, no red/green lines)**.", "",
             "| suite | method | sheet |", "|---|---|---|"]
    for s in sorted((OUT).glob("*/*/sheet.jpg")):
        rel = s.relative_to(OUT).as_posix()
        parts = rel.split("/")
        index.append(f"| {parts[0]} | {parts[1]} | [{rel}]({rel}) |")
    (OUT / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
