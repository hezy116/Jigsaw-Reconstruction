"""Split manifests and leakage checks for jigsaw experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_split(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _check_disjoint(a: set, b: set, label: str) -> None:
    overlap = a & b
    if overlap:
        raise ValueError(f"{label}: overlap {sorted(overlap)[:10]}")


def validate_split(split: dict[str, Any], available_objects: set | None = None) -> None:
    """Validate object-disjointness for group splits; require axes for controlled shifts."""
    if "name" not in split:
        raise ValueError("split missing name")
    kind = split.get("split_type", "object_disjoint")
    if kind == "object_disjoint":
        train = set(map(str, split.get("train_objects", [])))
        val = set(map(str, split.get("val_objects", [])))
        test = set(map(str, split.get("test_objects", [])))
        _check_disjoint(train, test, f"{split['name']} train/test")
        _check_disjoint(train, val, f"{split['name']} train/val")
        _check_disjoint(val, test, f"{split['name']} val/test")
        if available_objects is not None:
            for label, s in [("train", train), ("val", val), ("test", test)]:
                missing = s - set(map(str, available_objects))
                if missing:
                    raise ValueError(f"{split['name']} {label} unknown objects: {sorted(missing)[:5]}")
        for k, fold in enumerate(split.get("folds", [])):
            tr = set(map(str, fold.get("train_objects", [])))
            te = set(map(str, fold.get("test_objects", [])))
            _check_disjoint(tr, te, f"{split['name']} fold {k}")
            for j, inner in enumerate(fold.get("inner_folds", [])):
                itr = set(map(str, inner.get("train_objects", [])))
                ite = set(map(str, inner.get("test_objects", [])))
                _check_disjoint(itr, ite, f"{split['name']} fold {k} inner {j}")
        # low-data subsets must stay inside the train pool
        subsets = split.get("train_subsets", {})
        if subsets:
            pool = set(map(str, split.get("train_objects", [])))
            for n, objs in subsets.items():
                s = set(map(str, objs))
                if not s.issubset(pool):
                    raise ValueError(f"{split['name']} train_subset {n} not inside train_objects")
                _check_disjoint(s, test, f"{split['name']} subset {n}/test")
    elif kind == "controlled_shift":
        axes = split.get("controlled_axes")
        if not isinstance(axes, dict) or not axes:
            raise ValueError(f"{split['name']}: controlled_shift needs controlled_axes")
        # Object overlap is intentional for size/corruption/content shifts;
        # require at least one explicit axis to make that intent auditable.
    else:
        raise ValueError(f"unknown split_type {kind!r}")


def puzzle_ids_for_role(manifest, split: dict[str, Any], role: str = "test", *, fold: int | None = None) -> list[str]:
    """Select puzzle ids from a manifest for a split role (best-effort helper)."""
    if fold is not None and split.get("folds"):
        f = split["folds"][fold]
        objects = set(map(str, f.get(f"{role}_objects", f.get("test_objects" if role == "test" else "train_objects", []))))
    else:
        objects = set(map(str, split.get(f"{role}_objects", [])))
    axes = split.get("controlled_axes") or {}
    sizes = axes.get(f"{role}_sizes")
    size_set = set(sizes) if sizes else None
    out = []
    for pid, meta in manifest.items():
        if objects and str(meta.object_id) not in objects:
            continue
        if size_set is not None and f"{meta.rows}x{meta.cols}" not in size_set:
            continue
        out.append(pid)
    return sorted(out)
