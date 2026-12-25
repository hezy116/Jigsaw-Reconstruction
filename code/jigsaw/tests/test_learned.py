"""Leakage guards for the learned compatibility features."""

import numpy as np

from jigsaw.compat import mgc_matrices
from jigsaw.evaluate import load_ground_truth
from jigsaw.io import DEFAULT_DATA_ROOT, load_puzzle
from jigsaw.learned import extract_features


def test_features_do_not_depend_on_labels():
    puzzle = load_puzzle(DEFAULT_DATA_ROOT, "435617_4x5")
    gt = load_ground_truth(DEFAULT_DATA_ROOT)[puzzle.meta.puzzle_id]
    C = mgc_matrices(puzzle.images, piece_ids=puzzle.piece_ids)
    with_labels = extract_features(puzzle.images, C, gt, puzzle.meta.rows, puzzle.meta.cols)
    without_labels = extract_features(puzzle.images, C, None, puzzle.meta.rows, puzzle.meta.cols)
    assert np.array_equal(with_labels.X_H, without_labels.X_H)
    assert np.array_equal(with_labels.X_V, without_labels.X_V)
    # Labels are only stored beside the features; they do not enter X.
    assert with_labels.y_H.sum() > 0
    assert without_labels.y_H.sum() == 0
