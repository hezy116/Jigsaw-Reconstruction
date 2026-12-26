"""Unit tests for features_v2 and global_opt (Step 3)."""

import time
import numpy as np

from jigsaw.compat import mgc_matrices
from jigsaw.evaluate import load_ground_truth
from jigsaw.features_v2 import extract_features_v2, sinkhorn_affinity
from jigsaw.global_opt import (
    assemble_loop_anchored,
    assemble_strip_1d,
    loop_boost_compat,
    sinkhorn_cost,
    solve_hybrid_v2,
    solve_irls_lp,
)
from jigsaw.io import DEFAULT_DATA_ROOT, load_puzzle
from jigsaw.metrics import evaluate_prediction, is_bijection


def test_features_v2_no_leakage_and_speed():
    puzzle = load_puzzle(DEFAULT_DATA_ROOT, "435617_4x5")
    gt = load_ground_truth(DEFAULT_DATA_ROOT)[puzzle.meta.puzzle_id]
    t0 = time.perf_counter()
    b_gt = extract_features_v2(puzzle.images, puzzle.piece_ids, gt, puzzle.meta.rows, puzzle.meta.cols)
    dt = time.perf_counter() - t0
    b_no = extract_features_v2(puzzle.images, puzzle.piece_ids, None, puzzle.meta.rows, puzzle.meta.cols)

    assert dt < 2.0
    assert np.all(np.isfinite(b_gt.X_H))
    assert np.all(np.isfinite(b_gt.X_V))
    assert np.array_equal(b_gt.X_H, b_no.X_H)
    assert np.array_equal(b_gt.X_V, b_no.X_V)
    assert b_gt.y_H.sum() > 0
    assert b_no.y_H.sum() == 0
    assert len(b_gt.feature_names) == b_gt.X_H.shape[1]


def test_sinkhorn_doubly_stochastic():
    rng = np.random.default_rng(7)
    D = rng.uniform(0.1, 5.0, size=(10, 10))
    np.fill_diagonal(D, np.inf)
    P = sinkhorn_affinity(D)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-3)
    assert np.allclose(P.sum(axis=0), 1.0, atol=1e-3)
    assert np.allclose(np.diag(P), 0.0)


def test_global_opt_2d_and_1d_strip():
    puzzle = load_puzzle(DEFAULT_DATA_ROOT, "435617_4x5")
    gt = load_ground_truth(DEFAULT_DATA_ROOT)[puzzle.meta.puzzle_id]
    R, C_cols = puzzle.meta.rows, puzzle.meta.cols
    C = mgc_matrices(puzzle.images, piece_ids=puzzle.piece_ids)

    C_sink = sinkhorn_cost(C)
    C_loop = loop_boost_compat(C)
    assert C_sink.H.shape == (20, 20)
    assert C_loop.H.shape == (20, 20)

    res_la = assemble_loop_anchored(C_loop, R, C_cols)
    assert is_bijection(res_la.assignment, R, C_cols)

    res_lp = solve_irls_lp(C, R, C_cols)
    assert is_bijection(res_lp.assignment, R, C_cols)

    res_hyb = solve_hybrid_v2(C, R, C_cols, top_k_candidates=4)
    assert is_bijection(res_hyb.assignment, R, C_cols)
    assert len(res_hyb.candidates) >= 2
    assert "pointer_viol_rate" in res_hyb.uncertainty
    m = evaluate_prediction(res_hyb.assignment, gt, R, C_cols)
    assert m["exact_solve"] == 1

    # Synthetic 1x16 strip test
    rng = np.random.default_rng(12)
    strip_img = rng.integers(0, 255, size=(32, 256, 3), dtype=np.uint8)
    # Add smooth gradient so seams are well-defined
    xx = np.linspace(0, 200, 256, dtype=np.float32)[None, :, None]
    strip_img = np.clip(strip_img * 0.25 + xx, 0, 255).astype(np.uint8)
    pieces = np.stack([strip_img[:, k * 16 : (k + 1) * 16] for k in range(16)], axis=0)
    perm = rng.permutation(16)
    C_strip = mgc_matrices(pieces[perm], piece_ids=[int(p) + 1 for p in perm])
    st = assemble_strip_1d(C_strip, 1, 16)
    assert is_bijection(st.assignment, 1, 16)
    hyb_1d = solve_hybrid_v2(C_strip, 1, 16, top_k_candidates=3)
    assert is_bijection(hyb_1d.assignment, 1, 16)
