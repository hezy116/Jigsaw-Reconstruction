"""Data loading for the course jigsaw dataset.

Design rule: this module never reads ``ground_truth.csv`` or ``references/``.
Those are evaluator-only and are loaded in :mod:`jigsaw.evaluate`.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import cv2
import numpy as np

def _find_default_data_root() -> Path:
    """Locate ``project-data/02-jigsaw/generated`` without hard-coding depth."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "project-data" / "02-jigsaw" / "generated"
        if candidate.exists():
            return candidate
    # Fall back to the current working directory's sibling layout.
    return Path.cwd() / "project-data" / "02-jigsaw" / "generated"


DEFAULT_DATA_ROOT = _find_default_data_root()

_PIECE_RE = re.compile(r"piece_(\d+)")


def puzzle_sort_key(puzzle_id: str) -> tuple:
    """Stable order: object id numeric, then grid size string."""
    obj = puzzle_id.split("_", 1)[0]
    try:
        return (int(obj), puzzle_id)
    except ValueError:
        return (1 << 62, puzzle_id)


def parse_piece_id(name: str) -> int:
    """Parse ``piece_007.png`` -> 7. Fall back to a deterministic hash-free order."""
    m = _PIECE_RE.search(Path(name).stem)
    if m is None:
        raise ValueError(f"cannot parse piece id from {name!r}")
    return int(m.group(1))


@dataclass(frozen=True)
class PuzzleMeta:
    puzzle_id: str
    object_id: str
    rows: int
    cols: int
    piece_count: int
    reference_file: str | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.rows, self.cols


@dataclass
class Puzzle:
    meta: PuzzleMeta
    piece_ids: list[int]
    piece_paths: list[Path]
    images: np.ndarray | None = None  # (N, H, W, 3) uint8 RGB
    piece_size: tuple[int, int] | None = None  # (H, W)
    extra: dict = field(default_factory=dict)

    @property
    def n_pieces(self) -> int:
        return len(self.piece_ids)


def load_manifest(data_root: str | Path = DEFAULT_DATA_ROOT) -> dict[str, PuzzleMeta]:
    data_root = Path(data_root)
    path = data_root / "puzzles.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing puzzles.csv: {path}")
    out: dict[str, PuzzleMeta] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["puzzle_id"]
            out[pid] = PuzzleMeta(
                puzzle_id=pid,
                object_id=row["object_id"],
                rows=int(row["grid_rows"]),
                cols=int(row["grid_cols"]),
                piece_count=int(row["piece_count"]),
                reference_file=row.get("reference_file"),
            )
    return out


def list_puzzles(
    data_root: str | Path = DEFAULT_DATA_ROOT,
    sizes: Sequence[tuple[int, int]] | None = None,
) -> list[str]:
    manifest = load_manifest(data_root)
    ids = [pid for pid in manifest if sizes is None or manifest[pid].shape in set(sizes)]
    return sorted(ids, key=puzzle_sort_key)


def _piece_paths(piece_dir: Path) -> list[Path]:
    files = [p for p in piece_dir.iterdir() if p.suffix.lower() == ".png"]
    files.sort(key=lambda p: parse_piece_id(p.name))
    return files


def load_puzzle(
    data_root: str | Path,
    puzzle_id: str,
    *,
    load_images: bool = True,
    manifest: dict[str, PuzzleMeta] | None = None,
) -> Puzzle:
    data_root = Path(data_root)
    if manifest is None:
        manifest = load_manifest(data_root)
    if puzzle_id not in manifest:
        raise KeyError(f"unknown puzzle_id {puzzle_id!r}")
    meta = manifest[puzzle_id]
    piece_dir = data_root / "puzzles" / puzzle_id / "pieces"
    paths = _piece_paths(piece_dir)
    if len(paths) != meta.piece_count:
        raise ValueError(
            f"{puzzle_id}: found {len(paths)} pieces, expected {meta.piece_count}"
        )
    ids = [parse_piece_id(p.name) for p in paths]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{puzzle_id}: duplicate piece ids")
    if len(ids) != meta.rows * meta.cols:
        raise ValueError(
            f"{puzzle_id}: {len(ids)} pieces != rows*cols={meta.rows * meta.cols}"
        )

    puzzle = Puzzle(meta=meta, piece_ids=ids, piece_paths=paths)
    if load_images:
        imgs = []
        for p in paths:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                raise OSError(f"cannot read {p}")
            imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        shapes = {im.shape for im in imgs}
        if len(shapes) != 1:
            raise ValueError(f"{puzzle_id}: non-uniform piece sizes {sorted(shapes)}")
        puzzle.images = np.stack(imgs, axis=0)
        puzzle.piece_size = puzzle.images.shape[1:3]
    return puzzle


def iter_puzzles(
    data_root: str | Path = DEFAULT_DATA_ROOT,
    sizes: Sequence[tuple[int, int]] | None = None,
    *,
    load_images: bool = True,
) -> Iterator[Puzzle]:
    manifest = load_manifest(data_root)
    for puzzle_id in list_puzzles(data_root, sizes):
        yield load_puzzle(data_root, puzzle_id, load_images=load_images, manifest=manifest)
