import numpy as np

from jigsaw.compat import mgc_matrices, top1_stats
from jigsaw.evaluate import load_ground_truth
from jigsaw.io import DEFAULT_DATA_ROOT, load_puzzle


def _true_pairs(puzzle, gt):
    ids = puzzle.piece_ids
    idx = {p: i for i, p in enumerate(ids)}
    inv = {slot: p for p, slot in gt.items()}
    right, down = [], []
    R, C = puzzle.meta.rows, puzzle.meta.cols
    for p, (r, c) in gt.items():
        if c + 1 < C:
            right.append((idx[p], idx[inv[(r, c + 1)]]))
        if r + 1 < R:
            down.append((idx[p], idx[inv[(r + 1, c)]]))
    return right, down


def test_mgc_true_pair_ranking_and_transpose():
    puzzle = load_puzzle(DEFAULT_DATA_ROOT, "435617_4x5")
    gt = load_ground_truth(DEFAULT_DATA_ROOT)[puzzle.meta.puzzle_id]
    C = mgc_matrices(puzzle.images, piece_ids=puzzle.piece_ids)
    right, down = _true_pairs(puzzle, gt)
    assert top1_stats(C.H, right)["top1"] >= 0.9
    assert top1_stats(C.V, down)["top1"] >= 0.9
    assert np.isinf(np.diag(C.H)).all()
    assert np.isinf(np.diag(C.V)).all()
    assert C.left(0, 1) == C.H[1, 0]
    assert C.up(0, 1) == C.V[1, 0]
