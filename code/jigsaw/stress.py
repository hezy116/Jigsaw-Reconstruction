"""Complex / stress-test dataset builders for Type-1 jigsaw.

Suites
------
1. corruptions: clean / mild / medium / severe / low_contrast
   - global degradation before cutting (JPEG, blur, noise, illumination, cast)
   - severe adds uniform 2 px border erosion per piece
2. large: 6x14, 10x12, 12x16 grids (84 / 120 / 192 pieces)
3. repeated: synthetic 2x2 tiled texture with per-tile gain/noise
   (near-duplicate pieces; tests ambiguity / global constraints)

All outputs use the same dataset layout as the course data so the existing
CLI / evaluator works unchanged::

    <root>/puzzles.csv
    <root>/ground_truth.csv
    <root>/references/<pid>.jpg
    <root>/puzzles/<pid>/pieces/piece_XXX.png
    <root>/puzzles/<pid>/manifest.json
    <root>/dataset_meta.json
    <root>/sources.json
"""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COURSE_ROOT = PROJECT_ROOT.parent / "project-data" / "02-jigsaw"
EXTRA_ROOT = PROJECT_ROOT / "data" / "open-license"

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

STANDARD_GRIDS = [(4, 5), (6, 8), (8, 10)]
LARGE_GRIDS = [(6, 14), (10, 12), (12, 16)]

CORRUPTION_OBJECTS = ["435617", "436879", "437189", "437328", "92937", "108501", "136510", "156283"]
LARGE_OBJECTS = ["435617", "436879", "437328", "92937", "108501", "136510"]
REPEATED_OBJECTS = ["435617", "436879", "437328", "92937", "108501", "136510"]

CORRUPTIONS = {
    "clean": {},
    "mild": {"jpeg": 70, "noise": 5.0},
    "medium": {
        "jpeg": 40,
        "blur": 0.6,
        "noise": 10.0,
        "illum": (0.88, 1.12),
        "cast": (0.96, 1.0, 1.04),
    },
    "severe": {
        "jpeg": 20,
        "blur": 1.0,
        "noise": 18.0,
        "illum": (0.72, 1.28),
        "cast": (0.90, 1.0, 1.10),
        "erosion": 2,
    },
    "low_contrast": {"contrast": 0.30, "blur": 0.4, "noise": 2.0},
}


@dataclass
class SourceInfo:
    object_id: str
    dataset: str
    raw_path: Path
    title: str = ""
    creator: str = ""
    license: str = ""
    license_url: str = ""
    object_url: str = ""


def load_sources() -> dict[str, SourceInfo]:
    out: dict[str, SourceInfo] = {}
    met = json.loads((COURSE_ROOT / "sources.json").read_text(encoding="utf-8"))
    for im in met.get("images", []):
        oid = str(im["object_id"])
        out[oid] = SourceInfo(
            object_id=oid,
            dataset="met",
            raw_path=COURSE_ROOT / "raw" / im["filename"],
            title=im.get("title", ""),
            creator=im.get("artist", ""),
            license=im.get("license", "CC0 1.0"),
            license_url=im.get("license_url", ""),
            object_url=im.get("object_url", ""),
        )
    cle = json.loads((EXTRA_ROOT / "sources.json").read_text(encoding="utf-8"))
    for im in cle.get("images", []):
        oid = str(im["object_id"])
        out[oid] = SourceInfo(
            object_id=oid,
            dataset="cleveland",
            raw_path=EXTRA_ROOT / im.get("image_file", f"raw/{oid}.jpg"),
            title=im.get("title", ""),
            creator="; ".join(x for x in im.get("creators", []) if x),
            license=im.get("license", "CC0"),
            license_url=im.get("license_url", ""),
            object_url=im.get("object_url", ""),
        )
    return out


def _read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _replace_rows(path: Path, puzzle_id: str, rows: list[dict], fields: list[str]) -> None:
    keep = [r for r in _read_rows(path) if r.get("puzzle_id") != puzzle_id]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(keep + rows)


def _limit_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale >= 1.0:
        return img
    return cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


def _center_crop(img: np.ndarray, rows: int, cols: int) -> np.ndarray:
    h, w = img.shape[:2]
    ph, pw = h // rows, w // cols
    ch, cw = rows * ph, cols * pw
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return img[y0 : y0 + ch, x0 : x0 + cw]


def _jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _illumination(img: np.ndarray, lo: float, hi: float) -> np.ndarray:
    h, w = img.shape[:2]
    ramp = np.linspace(lo, hi, w, dtype=np.float32)[None, :, None]
    return np.clip(img.astype(np.float32) * ramp, 0, 255).astype(np.uint8)


def apply_corruption(img: np.ndarray, params: dict, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    if "jpeg" in params:
        out = _jpeg(out, params["jpeg"])
    if "blur" in params:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=float(params["blur"]))
    if "illum" in params:
        out = _illumination(out, *params["illum"])
    if "cast" in params:
        b, g, r = params["cast"]
        out = np.clip(out.astype(np.float32) * np.array([b, g, r], dtype=np.float32), 0, 255).astype(np.uint8)
    if "contrast" in params:
        scale = float(params["contrast"])
        f = out.astype(np.float32)
        mean = f.mean(axis=(0, 1), keepdims=True)
        out = np.clip(mean + scale * (f - mean), 0, 255).astype(np.uint8)
    if params.get("noise", 0) > 0:
        noise = rng.normal(0, params["noise"], out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def make_repeated(cropped: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Tile the top-left quarter 2x2 with small per-tile gain/noise."""
    h, w = cropped.shape[:2]
    hh, ww = h // 2, w // 2
    if hh <= 0 or ww <= 0:
        return cropped.copy()
    patch = cropped[:hh, :ww]
    tiled = np.tile(patch, (2, 2, 1))[:h, :w].astype(np.float32).copy()
    for ty in range(2):
        for tx in range(2):
            y0, y1 = ty * hh, min(h, (ty + 1) * hh)
            x0, x1 = tx * ww, min(w, (tx + 1) * ww)
            if y0 >= y1 or x0 >= x1:
                continue
            gain = 0.96 + 0.08 * rng.random()
            tile = tiled[y0:y1, x0:x1] * gain
            tile += rng.normal(0, 3.0, size=tile.shape)
            tiled[y0:y1, x0:x1] = tile
    return np.clip(tiled, 0, 255).astype(np.uint8)


def write_puzzle(
    root: Path,
    object_id: str,
    rows: int,
    cols: int,
    cropped: np.ndarray,
    *,
    seed: int,
    erosion: int = 0,
    extra: dict | None = None,
) -> str:
    pid = f"{object_id}_{rows}x{cols}"
    puzzle_dir = root / "puzzles" / pid
    shutil.rmtree(puzzle_dir, ignore_errors=True)
    piece_dir = puzzle_dir / "pieces"
    piece_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    h, w = cropped.shape[:2]
    ph, pw = h // rows, w // cols
    order = rng.permutation(rows * cols)
    records: list[dict] = []
    gt_rows: list[dict] = []
    for rank, cell_idx in enumerate(order):
        r, c = divmod(int(cell_idx), cols)
        piece = cropped[r * ph : (r + 1) * ph, c * pw : (c + 1) * pw]
        if erosion > 0:
            piece = piece[erosion : piece.shape[0] - erosion, erosion : piece.shape[1] - erosion]
        if piece.size == 0:
            raise ValueError(f"{pid}: erosion {erosion} removed the whole piece")
        name = f"piece_{rank + 1:03d}"
        rel = f"pieces/{name}.png"
        cv2.imwrite(str(puzzle_dir / rel), piece)
        rec = {
            "piece_id": rank + 1,
            "file": rel,
            "row": r,
            "col": c,
            "x": c * pw + erosion,
            "y": r * ph + erosion,
            "width": piece.shape[1],
            "height": piece.shape[0],
            "shuffle_index": rank,
        }
        records.append(rec)
        gt_rows.append(
            {
                "puzzle_id": pid,
                "object_id": object_id,
                "piece_id": name,
                "piece_file": f"puzzles/{pid}/{rel}",
                "row": r,
                "col": c,
                "x": c * pw + erosion,
                "y": r * ph + erosion,
                "width": piece.shape[1],
                "height": piece.shape[0],
            }
        )

    ref_rel = f"references/{pid}.jpg"
    ref_path = root / ref_rel
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ref_path), cropped, [cv2.IMWRITE_JPEG_QUALITY, 90])

    manifest = {
        "puzzle_id": pid,
        "object_id": object_id,
        "grid": [rows, cols],
        "piece_size": [ph - 2 * erosion, pw - 2 * erosion],
        "cell_size": [ph, pw],
        "erosion": erosion,
        "seed": seed,
        "reference_file": ref_rel,
        "pieces": sorted(records, key=lambda x: x["piece_id"]),
    }
    if extra:
        manifest.update(extra)
    (puzzle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    _replace_rows(
        root / "puzzles.csv",
        pid,
        [
            {
                "puzzle_id": pid,
                "object_id": object_id,
                "grid_rows": rows,
                "grid_cols": cols,
                "piece_count": rows * cols,
                "reference_file": ref_rel,
                "reference_width": w,
                "reference_height": h,
            }
        ],
        PUZZLE_FIELDS,
    )
    _replace_rows(root / "ground_truth.csv", pid, gt_rows, GT_FIELDS)
    return pid


def _write_sources(root: Path, objects: list[str], sources: dict[str, SourceInfo]) -> None:
    out = []
    for oid in objects:
        s = sources[oid]
        out.append(
            {
                "object_id": s.object_id,
                "source_dataset": s.dataset,
                "raw_path": str(s.raw_path),
                "title": s.title,
                "creator": s.creator,
                "license": s.license,
                "license_url": s.license_url,
                "object_url": s.object_url,
            }
        )
    (root / "sources.json").write_text(json.dumps({"images": out}, indent=2, ensure_ascii=False), encoding="utf-8")


def _seed(object_id: str, rows: int, cols: int, base: int = 20261223) -> int:
    try:
        oid = int(object_id)
    except ValueError:
        oid = abs(hash(object_id)) % 100000
    return base + (oid % 100000) + rows * 131 + cols * 17


def _reset_root(root: Path) -> None:
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)


def build_corruptions(out_root: Path, objects: list[str] | None = None) -> None:
    objects = objects or CORRUPTION_OBJECTS
    sources = load_sources()
    for level, params in CORRUPTIONS.items():
        root = out_root / "corruptions" / level
        _reset_root(root)
        _write_sources(root, objects, sources)
        for oid in objects:
            img = cv2.imread(str(sources[oid].raw_path), cv2.IMREAD_COLOR)
            if img is None:
                raise OSError(sources[oid].raw_path)
            img = _limit_side(img, 1024)
            for rows, cols in STANDARD_GRIDS:
                cropped = _center_crop(img, rows, cols)
                rng = np.random.default_rng(_seed(oid, rows, cols) + 7)
                degraded = apply_corruption(cropped, params, rng)
                write_puzzle(
                    root,
                    oid,
                    rows,
                    cols,
                    degraded,
                    seed=_seed(oid, rows, cols),
                    erosion=int(params.get("erosion", 0)),
                    extra={"suite": "corruptions", "level": level, "transform": params},
                )
        meta = {
            "name": f"corruptions_{level}",
            "suite": "corruptions",
            "level": level,
            "transform": params,
            "source_objects": objects,
            "grids": [list(g) for g in STANDARD_GRIDS],
            "max_side": 1024,
            "seed_policy": "20261223 + object_id%100000 + rows*131 + cols*17 (corruption RNG offset +7)",
            "notes": "Global degradation before cutting; severe level also erodes 2 px from every piece border.",
        }
        (root / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"corruptions/{level}: {len(objects)*len(STANDARD_GRIDS)} puzzles")


def build_large(out_root: Path, objects: list[str] | None = None) -> None:
    objects = objects or LARGE_OBJECTS
    sources = load_sources()
    root = out_root / "large"
    _reset_root(root)
    _write_sources(root, objects, sources)
    for oid in objects:
        img = cv2.imread(str(sources[oid].raw_path), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(sources[oid].raw_path)
        img = _limit_side(img, 1280)
        for rows, cols in LARGE_GRIDS:
            cropped = _center_crop(img, rows, cols)
            write_puzzle(
                root,
                oid,
                rows,
                cols,
                cropped,
                seed=_seed(oid, rows, cols),
                extra={"suite": "large", "grid": [rows, cols]},
            )
    meta = {
        "name": "large_grids",
        "suite": "large",
        "source_objects": objects,
        "grids": [list(g) for g in LARGE_GRIDS],
        "max_side": 1280,
        "seed_policy": "20261223 + object_id%100000 + rows*131 + cols*17",
        "notes": "Stress sizes beyond the course 4x5/6x8/8x10; includes non-square 6x14 and large 10x12/12x16.",
    }
    (root / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"large: {len(objects)*len(LARGE_GRIDS)} puzzles")


def build_repeated(out_root: Path, objects: list[str] | None = None) -> None:
    objects = objects or REPEATED_OBJECTS
    sources = load_sources()
    root = out_root / "repeated"
    _reset_root(root)
    _write_sources(root, objects, sources)
    for oid in objects:
        img = cv2.imread(str(sources[oid].raw_path), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(sources[oid].raw_path)
        img = _limit_side(img, 1024)
        for rows, cols in STANDARD_GRIDS:
            cropped = _center_crop(img, rows, cols)
            rng = np.random.default_rng(_seed(oid, rows, cols) + 31)
            repeated = make_repeated(cropped, rng)
            write_puzzle(
                root,
                oid,
                rows,
                cols,
                repeated,
                seed=_seed(oid, rows, cols),
                extra={"suite": "repeated", "synthetic": "2x2 tiled quarter with per-tile gain/noise"},
            )
    meta = {
        "name": "repeated_texture",
        "suite": "repeated",
        "source_objects": objects,
        "grids": [list(g) for g in STANDARD_GRIDS],
        "max_side": 1024,
        "seed_policy": "20261223 + object_id%100000 + rows*131 + cols*17 (tile RNG offset +31)",
        "notes": "Synthetic near-repetition: top-left quarter tiled 2x2, per-tile gain 0.96-1.04 and sigma=3 noise; near-duplicate pieces make local matching ambiguous.",
    }
    (root / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"repeated: {len(objects)*len(STANDARD_GRIDS)} puzzles")


def build_all(out_root: Path | None = None) -> None:
    out_root = out_root or (PROJECT_ROOT / "data" / "stress")
    out_root.mkdir(parents=True, exist_ok=True)
    build_corruptions(out_root)
    build_large(out_root)
    build_repeated(out_root)
    print(f"stress datasets written under {out_root}")
