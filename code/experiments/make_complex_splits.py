"""Build complex split manifests under data/splits/.

Run from jigsaw-project/code:
    python experiments/make_complex_splits.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "splits"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jigsaw.learned import grouped_folds  # noqa: E402
from jigsaw.splits import validate_split  # noqa: E402
from jigsaw.stress import (  # noqa: E402
    CORRUPTION_OBJECTS,
    LARGE_OBJECTS,
    REPEATED_OBJECTS,
)


def _write(name: str, payload: dict, info: dict) -> dict:
    path = OUT / f"{name}.json"
    payload.setdefault("schema_version", "1.0")
    payload["name"] = name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    validate_split(payload)
    return {"name": name, "file": path.name, "split_type": payload.get("split_type"), "sha256": digest, **info}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tax = pd.read_csv(ROOT / "results" / "image_taxonomy.csv")
    obj_tbl = tax[["dataset", "object_id", "scene", "medium", "edge", "flat", "regime"]].drop_duplicates(
        subset=["dataset", "object_id"]
    )
    obj_tbl["object_id"] = obj_tbl["object_id"].astype(str)
    orig = sorted(obj_tbl[obj_tbl.dataset == "original"].object_id)
    extra = sorted(obj_tbl[obj_tbl.dataset == "extra"].object_id)
    combined = sorted(set(orig + extra))
    info = obj_tbl.set_index("object_id").to_dict(orient="index")
    available = set(combined)

    entries = []

    def add_fold_split(name: str, objects: list[str], n_splits: int, seed: int, desc: str, *, notes: str = "") -> None:
        folds = grouped_folds(objects, n_splits=n_splits, seed=seed)
        all_objs = set(objects)
        fold_list = []
        for i, test in enumerate(folds):
            fold_list.append(
                {
                    "fold": i,
                    "train_objects": sorted(all_objs - set(test)),
                    "val_objects": [],
                    "test_objects": sorted(test),
                }
            )
        payload = {
            "split_type": "object_disjoint",
            "group_key": "object_id",
            "objects_universe": sorted(objects),
            "train_objects": [],
            "val_objects": [],
            "test_objects": [],
            "folds": fold_list,
            "description": desc,
            "notes": notes,
        }
        entries.append(_write(name, payload, {"description": desc}))

    add_fold_split("iid_5fold_original23", orig, 5, 0, "Object-grouped 5-fold on original 23 Met images.", notes="All 3 grids of an image stay in the same fold.")
    add_fold_split("iid_5fold_combined31", combined, 5, 0, "Object-grouped 5-fold on 23 Met + 8 Cleveland images.", notes="Medium/scene mix; same grouping rule.")

    # Sealed holdout: fold 0 objects are sealed.
    sealed = sorted(grouped_folds(orig, 5, 0)[0])
    dev = sorted(set(orig) - set(sealed))
    entries.append(
        _write(
            "sealed_5_original23",
            {
                "split_type": "object_disjoint",
                "group_key": "object_id",
                "objects_universe": orig,
                "train_objects": dev,
                "val_objects": [],
                "test_objects": sealed,
                "folds": [],
                "description": "Fixed sealed 5-image test set; 18-image dev pool for tuning.",
                "notes": "Selected by grouped_folds(seed=0)[0]; do not tune on sealed.",
            },
            {"description": "Sealed 5-image test; 18-image dev pool."},
        )
    )

    # Leave-one-source-out (LOPO).
    entries.append(
        _write(
            "loso_original23",
            {
                "split_type": "object_disjoint",
                "group_key": "object_id",
                "objects_universe": orig,
                "train_objects": [],
                "val_objects": [],
                "test_objects": [],
                "folds": [
                    {"fold": i, "train_objects": sorted(set(orig) - {o}), "val_objects": [], "test_objects": [o]}
                    for i, o in enumerate(orig)
                ],
                "description": "Leave-one-painting-out: 23 folds; each test = 1 source image (3 puzzles).",
                "notes": "High-variance per-fold estimates; report cluster bootstrap by object.",
            },
            {"description": "Leave-one-painting-out 23 folds."},
        )
    )

    # Nested group CV.
    outer_sets = grouped_folds(orig, 5, 0)
    outer_folds = []
    for i, test in enumerate(outer_sets):
        train = sorted(set(orig) - set(test))
        inner_sets = grouped_folds(train, 4, seed=100 + i)
        outer_folds.append(
            {
                "fold": i,
                "train_objects": train,
                "val_objects": [],
                "test_objects": sorted(test),
                "inner_folds": [
                    {
                        "fold": j,
                        "train_objects": sorted(set(train) - set(inner_test)),
                        "val_objects": [],
                        "test_objects": sorted(inner_test),
                    }
                    for j, inner_test in enumerate(inner_sets)
                ],
            }
        )
    entries.append(
        _write(
            "nested_group_cv_original23",
            {
                "split_type": "object_disjoint",
                "group_key": "object_id",
                "objects_universe": orig,
                "train_objects": [],
                "val_objects": [],
                "test_objects": [],
                "folds": outer_folds,
                "description": "5 outer folds x 4 inner folds by source image for hyperparameter / threshold selection.",
                "notes": "Use inner folds for tuning, outer test for reported OOF; never use outer test for selection.",
            },
            {"description": "Nested 5x4 grouped CV."},
        )
    )

    # Low-data learning curve on a fixed sealed test.
    rng = np.random.default_rng(42)
    pool = list(dev)
    subsets = {}
    for n in [1, 3, 5, 10, 18]:
        idx = rng.permutation(len(pool))[: min(n, len(pool))]
        subsets[str(n)] = sorted(pool[int(i)] for i in idx)
    entries.append(
        _write(
            "low_data_learning_curve",
            {
                "split_type": "object_disjoint",
                "group_key": "object_id",
                "objects_universe": orig,
                "train_objects": dev,
                "val_objects": [],
                "test_objects": sealed,
                "train_subsets": subsets,
                "folds": [],
                "description": "Fixed sealed 5-image test; train subsets of 1/3/5/10/18 dev images.",
                "notes": "Subsets are deterministic (seed 42) and nested inside the 18-image dev pool.",
            },
            {"description": "Low-data learning curve (1/3/5/10/18 images)."},
        )
    )

    # Domain shift: Met <-> Cleveland.
    entries.append(
        _write(
            "domain_shift_met_to_cleveland",
            {
                "split_type": "object_disjoint",
                "group_key": "object_id",
                "objects_universe": combined,
                "train_objects": orig,
                "val_objects": [],
                "test_objects": extra,
                "folds": [],
                "description": "Train on 23 Met paintings; test on 8 Cleveland images (paintings, prints, drawings, photographs).",
                "notes": "Institution + medium shift.",
            },
            {"description": "Met -> Cleveland domain shift."},
        )
    )
    entries.append(
        _write(
            "domain_shift_cleveland_to_met",
            {
                "split_type": "object_disjoint",
                "group_key": "object_id",
                "objects_universe": combined,
                "train_objects": extra,
                "val_objects": [],
                "test_objects": orig,
                "folds": [],
                "description": "Train on 8 Cleveland images; test on 23 Met paintings.",
                "notes": "Reverse institution shift; small train set.",
            },
            {"description": "Cleveland -> Met domain shift."},
        )
    )

    # Content shift by computational regime.
    flat = sorted(o for o in combined if info[o]["regime"] == "flat/dark")
    nonflat = sorted(o for o in combined if info[o]["regime"] != "flat/dark")
    entries.append(
        _write(
            "content_shift_nonflat_to_flat",
            {
                "split_type": "object_disjoint",
                "group_key": "object_id",
                "objects_universe": combined,
                "train_objects": nonflat,
                "val_objects": [],
                "test_objects": flat,
                "folds": [],
                "description": "Train on detail-rich/medium images; test on flat/dark images.",
                "notes": "Tests content-regime shift; flat/dark is the failure-prone regime.",
            },
            {"description": "Non-flat -> flat/dark content shift."},
        )
    )
    entries.append(
        _write(
            "content_shift_flat_to_nonflat",
            {
                "split_type": "object_disjoint",
                "group_key": "object_id",
                "objects_universe": combined,
                "train_objects": flat,
                "val_objects": [],
                "test_objects": nonflat,
                "folds": [],
                "description": "Train on flat/dark images; test on detail-rich/medium images.",
                "notes": "Reverse content shift.",
            },
            {"description": "Flat/dark -> non-flat content shift."},
        )
    )

    # Medium shift: painting -> non-painting (print/drawing/photo).
    paintings = sorted(o for o in combined if info[o]["medium"] == "painting")
    nonpaintings = sorted(o for o in combined if info[o]["medium"] != "painting")
    entries.append(
        _write(
            "medium_shift_painting_to_nonpainting",
            {
                "split_type": "object_disjoint",
                "group_key": "object_id",
                "objects_universe": combined,
                "train_objects": paintings,
                "val_objects": [],
                "test_objects": nonpaintings,
                "folds": [],
                "description": "Train on paintings; test on prints / drawings / photographs.",
                "notes": "Test set has 6 Cleveland images x 3 grids = 18 puzzles.",
            },
            {"description": "Painting -> print/drawing/photo medium shift."},
        )
    )

    # Controlled shifts: same objects, different task axes.
    entries.append(
        _write(
            "size_shift_official",
            {
                "split_type": "controlled_shift",
                "group_key": "puzzle_size",
                "objects_universe": orig,
                "train_objects": orig,
                "val_objects": [],
                "test_objects": orig,
                "controlled_axes": {"train_sizes": ["4x5", "6x8"], "test_sizes": ["8x10"]},
                "folds": [],
                "description": "Same 23 images: train on 4x5/6x8, test on 8x10.",
                "notes": "Measures grid-size generalization; objects intentionally overlap.",
            },
            {"description": "Official size shift 4x5+6x8 -> 8x10."},
        )
    )
    entries.append(
        _write(
            "size_shift_to_large",
            {
                "split_type": "controlled_shift",
                "group_key": "puzzle_size",
                "objects_universe": LARGE_OBJECTS,
                "train_objects": LARGE_OBJECTS,
                "val_objects": [],
                "test_objects": LARGE_OBJECTS,
                "controlled_axes": {
                    "train_sizes": ["4x5", "6x8", "8x10"],
                    "test_sizes": ["6x14", "10x12", "12x16"],
                    "test_dataset": "data/stress/large",
                },
                "folds": [],
                "description": "Same 6 images: train on official sizes, test on large / non-square stress grids (84/120/192 pieces).",
                "notes": "Same objects; isolates scale effect.",
            },
            {"description": "Official sizes -> large stress grids."},
        )
    )
    entries.append(
        _write(
            "corruption_shift",
            {
                "split_type": "controlled_shift",
                "group_key": "object_id",
                "objects_universe": CORRUPTION_OBJECTS,
                "train_objects": CORRUPTION_OBJECTS,
                "val_objects": [],
                "test_objects": CORRUPTION_OBJECTS,
                "controlled_axes": {
                    "train_domains": ["corruptions/clean"],
                    "test_domains": [
                        "corruptions/mild",
                        "corruptions/medium",
                        "corruptions/severe",
                        "corruptions/low_contrast",
                    ],
                },
                "folds": [],
                "description": "Same 8 images: train/calibrate on clean, test on 4 degradation levels.",
                "notes": "Controlled robustness split; objects intentionally overlap; see data/stress/corruptions.",
            },
            {"description": "Clean -> corruption ladder (mild/medium/severe/low-contrast)."},
        )
    )
    entries.append(
        _write(
            "repeated_texture_shift",
            {
                "split_type": "controlled_shift",
                "group_key": "object_id",
                "objects_universe": REPEATED_OBJECTS,
                "train_objects": REPEATED_OBJECTS,
                "val_objects": [],
                "test_objects": REPEATED_OBJECTS,
                "controlled_axes": {
                    "train_domains": ["official_clean"],
                    "test_domains": ["stress/repeated"],
                },
                "folds": [],
                "description": "Same 6 images: test on synthetic near-repeated texture puzzles.",
                "notes": "Near-duplicate pieces make local matching ambiguous; exact solve may be ill-posed without global constraints.",
            },
            {"description": "Clean -> synthetic repeated-texture shift."},
        )
    )

    (OUT / "splits_manifest.json").write_text(
        json.dumps({"version": "1.0", "splits": entries}, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Complex split manifests",
        "",
        "All files are frozen JSON manifests under `data/splits/`; each has a SHA256 in `splits_manifest.json`.",
        "Use `jigsaw.splits.validate_split()` and `puzzle_ids_for_role()` in experiments.",
        "",
        "## Leakage rules",
        "",
        "- `object_disjoint` splits: `train_objects`, `val_objects`, `test_objects` are pairwise disjoint by `object_id`",
        "  (all three grid sizes of an image stay together).",
        "- `controlled_shift` splits intentionally reuse the same source images across axes (size / corruption /",
        "  repeated texture). They measure *controlled* shift, not unseen-image generalization. Never report them",
        "  as object-disjoint generalization scores.",
        "- `sealed_5_original23`: the 5 test images are fixed; tune only on the 18-image dev pool.",
        "- `nested_group_cv_original23`: use inner folds for hyperparameters/thresholds, outer fold for the reported score.",
        "",
        "## Split list",
        "",
        "| split | type | train | test | what it tests |",
        "|---|---|---|---|---|",
    ]
    desc = {e["name"]: e["description"] for e in entries}
    rows = [
        ("iid_5fold_original23", "object_disjoint", "5 folds", "held-out fold", desc["iid_5fold_original23"]),
        ("iid_5fold_combined31", "object_disjoint", "5 folds", "held-out fold", desc["iid_5fold_combined31"]),
        ("sealed_5_original23", "object_disjoint", "18 dev objects", "5 sealed objects", desc["sealed_5_original23"]),
        ("loso_original23", "object_disjoint", "22 objects/fold", "1 object/fold", desc["loso_original23"]),
        ("nested_group_cv_original23", "object_disjoint", "outer 5 / inner 4", "outer fold", desc["nested_group_cv_original23"]),
        ("low_data_learning_curve", "object_disjoint", "1/3/5/10/18 objects", "5 sealed objects", desc["low_data_learning_curve"]),
        ("domain_shift_met_to_cleveland", "object_disjoint", "23 Met", "8 Cleveland", desc["domain_shift_met_to_cleveland"]),
        ("domain_shift_cleveland_to_met", "object_disjoint", "8 Cleveland", "23 Met", desc["domain_shift_cleveland_to_met"]),
        ("content_shift_nonflat_to_flat", "object_disjoint", "non-flat objects", "flat/dark objects", desc["content_shift_nonflat_to_flat"]),
        ("content_shift_flat_to_nonflat", "object_disjoint", "flat/dark objects", "non-flat objects", desc["content_shift_flat_to_nonflat"]),
        ("medium_shift_painting_to_nonpainting", "object_disjoint", "paintings", "print/drawing/photo", desc["medium_shift_painting_to_nonpainting"]),
        ("size_shift_official", "controlled_shift", "4x5 + 6x8", "8x10", desc["size_shift_official"]),
        ("size_shift_to_large", "controlled_shift", "official sizes", "6x14/10x12/12x16", desc["size_shift_to_large"]),
        ("corruption_shift", "controlled_shift", "clean", "mild/medium/severe/low_contrast", desc["corruption_shift"]),
        ("repeated_texture_shift", "controlled_shift", "clean", "synthetic repeated", desc["repeated_texture_shift"]),
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    lines += [
        "",
        "## Stress datasets",
        "",
        "- `data/stress/corruptions/{clean,mild,medium,severe,low_contrast}`: 8 images x 3 sizes = 24 puzzles each.",
        "- `data/stress/large`: 6 images x (6x14, 10x12, 12x16) = 18 puzzles.",
        "- `data/stress/repeated`: 6 images x 3 sizes = 18 synthetic near-repeated puzzles.",
        "",
        "Regenerate: `python experiments/build_stress_datasets.py && python experiments/make_complex_splits.py`.",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(entries)} splits to {OUT}")


if __name__ == "__main__":
    main()
