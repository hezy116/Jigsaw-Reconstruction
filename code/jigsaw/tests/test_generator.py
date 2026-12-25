import csv
import json

import cv2
import numpy as np

from jigsaw.evaluate import check_tiling, load_ground_truth
from jigsaw.generator import generate_puzzle
from jigsaw.io import load_manifest, load_puzzle


def _make_image(path, h=205, w=307):
    rng = np.random.default_rng(0)
    base = np.zeros((h, w, 3), dtype=np.uint8)
    base[:, :, 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    base[:, :, 1] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    noise = rng.integers(0, 40, size=(h, w, 3), dtype=np.uint8)
    img = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), img)
    return img


def test_generate_reconstruct_and_load(tmp_path):
    img_path = tmp_path / "src.png"
    _make_image(img_path)
    out = tmp_path / "out"
    manifest = generate_puzzle(img_path, 3, 4, out, seed=7)
    pid = manifest["puzzle_id"]
    pdir = out / "puzzles" / pid
    assert manifest["grid"] == [3, 4]
    assert len(manifest["pieces"]) == 12
    assert (pdir / "manifest.json").exists()
    assert (out / "references" / f"{pid}.png").exists()

    # Generated dataset is loadable by the same solver/evaluator code.
    loaded = load_puzzle(out, pid)
    assert loaded.n_pieces == 12
    assert load_manifest(out)[pid].shape == (3, 4)
    assert load_ground_truth(out)[pid]
    assert check_tiling(out, pid)["equal"]

    # Manual reconstruction from the CSV.
    ref = cv2.imread(str(out / "references" / f"{pid}.png"))
    canvas = np.zeros_like(ref)
    with (out / "ground_truth.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12
    for row in rows:
        piece = cv2.imread(str(out / row["piece_file"]))
        x, y = int(row["x"]), int(row["y"])
        h, w = piece.shape[:2]
        canvas[y : y + h, x : x + w] = piece
    assert np.array_equal(canvas, ref)


def test_generate_is_deterministic(tmp_path):
    img_path = tmp_path / "src.png"
    _make_image(img_path)
    m1 = generate_puzzle(img_path, 2, 3, tmp_path / "a", seed=11)
    m2 = generate_puzzle(img_path, 2, 3, tmp_path / "b", seed=11)
    assert m1["pieces"] == m2["pieces"]
    for rec in m1["pieces"]:
        a = cv2.imread(str(tmp_path / "a" / "puzzles" / m1["puzzle_id"] / rec["file"]))
        b = cv2.imread(str(tmp_path / "b" / "puzzles" / m2["puzzle_id"] / rec["file"]))
        assert np.array_equal(a, b)


def test_manifest_files_and_cells_are_consistent(tmp_path):
    img_path = tmp_path / "src.png"
    _make_image(img_path)
    out = tmp_path / "out"
    m = generate_puzzle(img_path, 4, 5, out, seed=3)
    pdir = out / "puzzles" / m["puzzle_id"]
    cells = {(p["row"], p["col"]) for p in m["pieces"]}
    assert len(cells) == 20
    files = {p["file"] for p in m["pieces"]}
    assert len(files) == 20
    for p in m["pieces"]:
        assert (pdir / p["file"]).exists()
    assert json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))["seed"] == 3
