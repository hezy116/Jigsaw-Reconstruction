"""Reproducible Type-1 jigsaw generator.

The output has the same layout as the course data, so the generated dataset
can be loaded by :mod:`jigsaw.io` and evaluated by :mod:`jigsaw.evaluate`::

    <out_root>/
      puzzles.csv
      ground_truth.csv
      references/<puzzle_id>.png
      puzzles/<puzzle_id>/
        manifest.json
        pieces/piece_XXX.png

Pieces are named in shuffled order, so filenames carry no position. The
manifest and ground_truth.csv keep the original (row, col), coordinates,
crop, and seed.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

PUZZLE_FIELDS = [
    "puzzle_id",
    "object_id",
    "grid_rows",
    "grid_cols",
    "piece_count",
    "reference_file",
    "reference_width",
    "reference_height",
]
GT_FIELDS = [
    "puzzle_id",
    "object_id",
    "piece_id",
    "piece_file",
    "row",
    "col",
    "x",
    "y",
    "width",
    "height",
]


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _replace_puzzle_rows(path: Path, puzzle_id: str, rows: list[dict], fields: list[str]) -> None:
    existing = [r for r in _read_csv(path) if r.get("puzzle_id") != puzzle_id]
    _write_csv(path, existing + rows, fields)


def generate_puzzle(
    image_path: str | Path,
    rows: int,
    cols: int,
    out_root: str | Path,
    *,
    seed: int = 0,
    save_reference: bool = True,
    crop: str = "center",
    puzzle_id: str | None = None,
) -> dict:
    image_path = Path(image_path)
    out_root = Path(out_root)
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"cannot read {image_path}")
    h, w = img.shape[:2]
    ph, pw = h // rows, w // cols
    if ph <= 0 or pw <= 0:
        raise ValueError(f"image {w}x{h} too small for {rows}x{cols}")
    ch, cw = rows * ph, cols * pw
    if crop == "center":
        y0 = (h - ch) // 2
        x0 = (w - cw) // 2
    elif crop == "top_left":
        y0 = x0 = 0
    else:
        raise ValueError(crop)
    cropped = img[y0 : y0 + ch, x0 : x0 + cw]

    pid = puzzle_id or f"{image_path.stem}_{rows}x{cols}"
    object_id = image_path.stem
    puzzle_dir = out_root / "puzzles" / pid
    piece_dir = puzzle_dir / "pieces"
    piece_dir.mkdir(parents=True, exist_ok=True)
    for old in piece_dir.glob("*.png"):
        old.unlink()

    rng = np.random.default_rng(seed)
    cells = [(r, c) for r in range(rows) for c in range(cols)]
    order = rng.permutation(len(cells))
    records = []
    gt_rows = []
    for shuffle_rank, cell_idx in enumerate(order):
        r, c = cells[int(cell_idx)]
        piece = cropped[r * ph : (r + 1) * ph, c * pw : (c + 1) * pw]
        piece_name = f"piece_{shuffle_rank + 1:03d}"
        file = f"pieces/{piece_name}.png"
        cv2.imwrite(str(puzzle_dir / file), piece)
        rec = {
            "piece_id": shuffle_rank + 1,
            "file": file,
            "row": r,
            "col": c,
            "x": c * pw,
            "y": r * ph,
            "width": pw,
            "height": ph,
            "shuffle_index": shuffle_rank,
        }
        records.append(rec)
        gt_rows.append(
            {
                "puzzle_id": pid,
                "object_id": object_id,
                "piece_id": piece_name,
                "piece_file": f"puzzles/{pid}/{file}",
                "row": r,
                "col": c,
                "x": c * pw,
                "y": r * ph,
                "width": pw,
                "height": ph,
            }
        )

    reference_file = f"references/{pid}.png" if save_reference else ""
    if save_reference:
        ref_path = out_root / reference_file
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ref_path), cropped)

    manifest = {
        "puzzle_id": pid,
        "object_id": object_id,
        "source_image": str(image_path),
        "grid": [rows, cols],
        "piece_size": [ph, pw],
        "crop": f"{crop}_y{y0}_x{x0}_{cw}x{ch}",
        "seed": seed,
        "pieces": sorted(records, key=lambda x: x["piece_id"]),
    }
    (puzzle_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    _replace_puzzle_rows(
        out_root / "puzzles.csv",
        pid,
        [
            {
                "puzzle_id": pid,
                "object_id": object_id,
                "grid_rows": rows,
                "grid_cols": cols,
                "piece_count": len(records),
                "reference_file": reference_file,
                "reference_width": cw,
                "reference_height": ch,
            }
        ],
        PUZZLE_FIELDS,
    )
    _replace_puzzle_rows(out_root / "ground_truth.csv", pid, gt_rows, GT_FIELDS)
    return manifest
