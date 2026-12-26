"""Corruption-augmented learned compatibility model + stress evaluation.

Trains on clean + mild/medium/severe/low_contrast augmentations of source
images that are NOT in the stress test object set, then evaluates zero-shot
on the stress datasets.

Run from jigsaw-project/code:
    python experiments/train_robust_learned.py
"""

from __future__ import annotations

import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ORIG = ROOT.parent / "project-data" / "02-jigsaw" / "generated"
EXTRA = ROOT / "data" / "open-license" / "generated"
STRESS = ROOT / "data" / "stress"
OUT = ROOT / "results" / "stress_robust"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jigsaw.assemble import assemble  # noqa: E402
from jigsaw.compat import mgc_matrices  # noqa: E402
from jigsaw.evaluate import load_ground_truth  # noqa: E402
from jigsaw.io import list_puzzles, load_manifest, load_puzzle  # noqa: E402
from jigsaw.learned import (  # noqa: E402
    extract_features,
    fuse,
    predict_bundle,
    save_model,
    train_model,
)
from jigsaw.metrics import evaluate_prediction  # noqa: E402
from jigsaw.stress import CORRUPTIONS, CORRUPTION_OBJECTS, apply_corruption  # noqa: E402

LEVELS = ["clean", "mild", "medium", "severe", "low_contrast"]


def _reconstruct_canvas(
    images: np.ndarray, piece_ids: list[int], gt: dict[int, tuple[int, int]], rows: int, cols: int
) -> np.ndarray:
    ph, pw = images.shape[1], images.shape[2]
    canvas = np.zeros((rows * ph, cols * pw, 3), dtype=images.dtype)
    idx = {pid: i for i, pid in enumerate(piece_ids)}
    for pid, (r, c) in gt.items():
        canvas[r * ph : (r + 1) * ph, c * pw : (c + 1) * pw] = images[idx[pid]]
    return canvas


def _augment_images(
    images: np.ndarray,
    piece_ids: list[int],
    gt: dict[int, tuple[int, int]],
    rows: int,
    cols: int,
    level: str,
    rng: np.random.Generator,
) -> np.ndarray:
    if level == "clean":
        return images
    params = dict(CORRUPTIONS[level])
    # Cast is specified in BGR order (stress builder reads with cv2 BGR);
    # images here are RGB, so reverse the channel gains.
    if "cast" in params:
        b, g, r = params["cast"]
        params["cast"] = (r, g, b)
    canvas = _reconstruct_canvas(images, piece_ids, gt, rows, cols)
    degraded = apply_corruption(canvas, params, rng)
    ph, pw = images.shape[1], images.shape[2]
    k = int(params.get("erosion", 0))
    idx = {pid: i for i, pid in enumerate(piece_ids)}
    out = np.empty((len(piece_ids), ph - 2 * k, pw - 2 * k, 3), dtype=images.dtype)
    for pid, (r, c) in gt.items():
        tile = degraded[r * ph : (r + 1) * ph, c * pw : (c + 1) * pw]
        if k > 0:
            tile = tile[k : ph - k, k : pw - k]
        out[idx[pid]] = tile
    return out


def build_training_bundles(exclude: set[str]) -> dict:
    bundles = {}
    for root in [ORIG, EXTRA]:
        manifest = load_manifest(root)
        gt_all = load_ground_truth(root)
        pids = [p for p in list_puzzles(root) if str(manifest[p].object_id) not in exclude]
        for pid in pids:
            pz = load_puzzle(root, pid)
            rows, cols = pz.meta.rows, pz.meta.cols
            seed_base = zlib.crc32(pid.encode()) % 100000
            for li, level in enumerate(LEVELS):
                rng = np.random.default_rng(seed_base + li * 97)
                imgs = _augment_images(
                    pz.images, pz.piece_ids, gt_all[pid], rows, cols, level, rng
                )
                C = mgc_matrices(imgs, piece_ids=pz.piece_ids)
                bundles[f"{pid}__{level}"] = extract_features(
                    imgs, C, gt_all[pid], rows, cols
                )
    return bundles


def eval_root(model, root: Path, suite: str) -> list[dict]:
    gt_all = load_ground_truth(root)
    manifest = load_manifest(root)
    rows = []
    pred_dir = OUT / "predictions" / suite
    pred_dir.mkdir(parents=True, exist_ok=True)
    for pid in list_puzzles(root):
        pz = load_puzzle(root, pid)
        g = gt_all[pid]
        rows_n, cols_n = pz.meta.rows, pz.meta.cols
        t0 = time.perf_counter()
        C = mgc_matrices(pz.images, piece_ids=pz.piece_ids)
        bundle = extract_features(pz.images, C, None, rows_n, cols_n)
        LH, LV = predict_bundle(model, bundle)
        Cf = fuse(C, LH, LV, 0.0)
        res = assemble(Cf, rows_n, cols_n)
        dt = time.perf_counter() - t0
        m = evaluate_prediction(res.assignment, g, rows_n, cols_n)
        size = f"{rows_n}x{cols_n}"
        rows.append(
            {
                "suite": suite,
                "size": size,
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
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    exclude = set(CORRUPTION_OBJECTS)
    print("building augmented training bundles...")
    t0 = time.perf_counter()
    bundles = build_training_bundles(exclude)
    print(f"  {len(bundles)} bundles in {time.perf_counter()-t0:.1f}s")
    t0 = time.perf_counter()
    model = train_model(bundles, list(bundles.keys()), seed=0, neg_per_pos=3)
    print(f"  trained in {time.perf_counter()-t0:.1f}s")
    save_model(model, OUT / "robust_model.joblib")
    (OUT / "robust_model.json").write_text(
        json.dumps(
            {
                "train_objects_excluded": sorted(exclude),
                "levels": LEVELS,
                "n_bundles": len(bundles),
                "seed": 0,
                "note": "trained on clean + 4 corruption augmentations of 19 Met + 4 Cleveland objects; stress objects held out",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    suites = []
    for level in ["clean", "mild", "medium", "severe", "low_contrast"]:
        suites.append((STRESS / "corruptions" / level, f"corruptions/{level}"))
    suites.append((STRESS / "large", "large"))
    suites.append((STRESS / "repeated", "repeated"))
    rows = []
    for root, name in suites:
        print("eval", name)
        rows.extend(eval_root(model, root, name))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "runs.csv", index=False)
    agg = (
        df.groupby(["suite", "size"])
        .agg(n=("puzzle_id", "count"), exact=("exact_solve", "sum"),
             placement=("placement_acc", "mean"), neighbor_h=("neighbor_h_acc", "mean"),
             neighbor_v=("neighbor_v_acc", "mean"), runtime=("runtime_s", "median"))
        .reset_index()
        .round(4)
    )
    agg.to_csv(OUT / "summary.csv", index=False)
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
