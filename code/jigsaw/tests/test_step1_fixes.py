"""Regression tests for Step 1 bug fixes and torus cyclic shift."""

import numpy as np

from jigsaw.compat import mgc_matrices
from jigsaw.evaluate import load_ground_truth
from jigsaw.improve import cyclic_shift_search
from jigsaw.io import DEFAULT_DATA_ROOT, load_puzzle
from jigsaw.learned import _direction_features
from jigsaw.metrics import evaluate_prediction


def test_mgc_reverse_sign_on_smooth_gradient_ramp():
    # Create a smooth linear horizontal & vertical gradient image (4x5 pieces of 16x16)
    # with small noise so per-channel gradient covariance is non-singular.
    rng = np.random.default_rng(0)
    rows, cols, ph, pw = 4, 5, 16, 16
    H_img, W_img = rows * ph, cols * pw
    yy, xx = np.mgrid[0:H_img, 0:W_img]
    base = np.stack(
        [
            20.0 + 2.0 * xx,
            40.0 + 2.0 * yy,
            10.0 + 1.0 * xx + 1.0 * yy,
        ],
        axis=-1,
    )
    img = np.clip(base + rng.normal(0, 1.5, size=base.shape), 0, 255).astype(np.uint8)
    pieces = []
    for r in range(rows):
        for c in range(cols):
            pieces.append(img[r * ph : (r + 1) * ph, c * pw : (c + 1) * pw])
    pieces = np.stack(pieces, axis=0)
    C = mgc_matrices(pieces)
    # True right neighbor (0 -> 1) should have much smaller cost than reverse (1 -> 0) or distant piece (0 -> 4).
    assert C.H[0, 1] < C.H[1, 0] * 0.1
    assert C.H[0, 1] < C.H[0, 4] * 0.1
    # True down neighbor (0 -> cols) should have much smaller cost than (cols -> 0).
    assert C.V[0, cols] < C.V[cols, 0] * 0.1


def test_learned_ncc_feature_alignment():
    # Piece 0's right edge and Piece 1's left edge share a distinct non-symmetric pattern.
    # Piece 1's right edge and Piece 0's left edge are orthogonal/opposite.
    rng = np.random.default_rng(42)
    L = 32
    sig = np.linspace(-1.0, 1.0, L)[:, None] * np.array([1.0, -0.5, 0.25])
    sig2 = np.cos(np.linspace(0, 2 * np.pi, L))[:, None] * np.array([0.5, 1.0, -0.5])
    A = rng.normal(0, 0.01, size=(3, L, 3)).astype(np.float32)
    B = rng.normal(0, 0.01, size=(3, L, 3)).astype(np.float32)
    A[0] = sig
    B[1] = sig  # (i=0, j=1) matches!
    A[1] = sig2
    B[0] = -sig2  # (i=1, j=0) anti-correlated!
    D = np.ones((3, 3), dtype=np.float32)
    np.fill_diagonal(D, np.inf)
    feats = _direction_features(A, B, D)
    ncc_idx = 15  # ncc is the 16th feature (0-indexed 15)
    assert feats[0, 1, ncc_idx] > 0.99
    assert feats[1, 0, ncc_idx] < -0.99


def test_cyclic_shift_search_recovers_rolled_grid():
    puzzle = load_puzzle(DEFAULT_DATA_ROOT, "435617_4x5")
    gt = load_ground_truth(DEFAULT_DATA_ROOT)[puzzle.meta.puzzle_id]
    rows, cols = puzzle.meta.rows, puzzle.meta.cols
    C = mgc_matrices(puzzle.images, piece_ids=puzzle.piece_ids)
    # Cyclically shift ground truth by (1 row, 2 cols)
    rolled = {pid: ((r + 1) % rows, (c + 2) % cols) for pid, (r, c) in gt.items()}
    m_before = evaluate_prediction(rolled, gt, rows, cols)
    assert m_before["exact_solve"] == 0
    res = cyclic_shift_search(rolled, C, rows, cols)
    m_after = evaluate_prediction(res.assignment, gt, rows, cols)
    assert m_after["exact_solve"] == 1
