import json
from pathlib import Path

import pytest

from jigsaw.splits import load_split, validate_split

SPLITS = Path(__file__).resolve().parents[3] / "data" / "splits"


def test_all_split_manifests_exist_and_validate():
    files = sorted(SPLITS.glob("*.json"))
    assert files, "no split manifests found"
    for f in files:
        if f.name == "splits_manifest.json":
            continue
        split = load_split(f)
        validate_split(split)
    manifest = json.loads((SPLITS / "splits_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["splits"]) >= 10


def test_object_disjoint_examples():
    s = load_split(SPLITS / "sealed_5_original23.json")
    assert not (set(s["train_objects"]) & set(s["test_objects"]))
    assert len(s["test_objects"]) == 5
