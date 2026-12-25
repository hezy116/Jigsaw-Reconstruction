from pathlib import Path

import numpy as np

from jigsaw.evaluate import check_tiling, load_ground_truth, oracle_prediction
from jigsaw.io import DEFAULT_DATA_ROOT, list_puzzles, load_manifest, load_puzzle
from jigsaw.metrics import evaluate_prediction


def test_manifest_counts():
    manifest = load_manifest(DEFAULT_DATA_ROOT)
    assert len(manifest) == 69
    shapes = {}
    for meta in manifest.values():
        shapes[meta.shape] = shapes.get(meta.shape, 0) + 1
    assert shapes == {(4, 5): 23, (6, 8): 23, (8, 10): 23}


def test_load_one_puzzle():
    puzzle = load_puzzle(DEFAULT_DATA_ROOT, "435617_4x5")
    assert puzzle.n_pieces == 20
    assert puzzle.images is not None
    assert puzzle.images.shape[0] == 20
    assert puzzle.images.shape[3] == 3
    assert puzzle.piece_size == (240, 144)
    assert len(set(puzzle.piece_ids)) == 20


def test_tiling_matches_reference():
    result = check_tiling(DEFAULT_DATA_ROOT, "435617_4x5")
    assert result["equal"], result
    assert result["mae"] == 0.0


def test_oracle_is_perfect():
    gt = load_ground_truth(DEFAULT_DATA_ROOT)
    manifest = load_manifest(DEFAULT_DATA_ROOT)
    for pid in ["435617_4x5", "436525_6x8", "437328_8x10"]:
        pred = oracle_prediction(gt[pid])
        out = evaluate_prediction(pred, gt[pid], *manifest[pid].shape)
        assert out["placement_acc"] == 1.0
        assert out["neighbor_h_acc"] == 1.0
        assert out["neighbor_v_acc"] == 1.0
        assert out["exact_solve"] == 1


def test_random_is_near_chance():
    puzzle = load_puzzle(DEFAULT_DATA_ROOT, "435617_4x5", load_images=False)
    gt = load_ground_truth(DEFAULT_DATA_ROOT)[puzzle.meta.puzzle_id]
    from jigsaw.evaluate import random_prediction

    reps = [random_prediction(puzzle.piece_ids, 4, 5, seed=s) for s in range(20)]
    placements = [evaluate_prediction(p, gt, 4, 5)["placement_acc"] for p in reps]
    assert 0.0 <= float(np.mean(placements)) < 0.15  # 1/20 = 0.05
