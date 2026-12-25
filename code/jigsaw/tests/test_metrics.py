import pytest

from jigsaw.metrics import (
    evaluate_prediction,
    exact_solve,
    is_bijection,
    neighbor_accuracy,
    placement_accuracy,
)


def _gt_2x2():
    return {0: (0, 0), 1: (0, 1), 2: (1, 0), 3: (1, 1)}


def test_perfect():
    gt = _gt_2x2()
    h, v = neighbor_accuracy(gt, gt, 2, 2)
    assert h == 1.0 and v == 1.0
    assert placement_accuracy(gt, gt) == 1.0
    assert exact_solve(gt, gt)


def test_swap_top_row():
    gt = _gt_2x2()
    pred = dict(gt)
    pred[0], pred[1] = gt[1], gt[0]
    assert placement_accuracy(pred, gt) == 0.5
    h, v = neighbor_accuracy(pred, gt, 2, 2)
    # The bottom row pair (2,3) is untouched, so horizontal == 1/2.
    assert h == 0.5 and v == 0.0
    assert not exact_solve(pred, gt)


def test_missing_piece():
    gt = _gt_2x2()
    pred = dict(gt)
    del pred[3]
    assert placement_accuracy(pred, gt) == 0.75
    assert not exact_solve(pred, gt)
    assert not is_bijection(pred, 2, 2)


def test_bijection():
    gt = _gt_2x2()
    assert is_bijection(gt, 2, 2)
    bad = dict(gt)
    bad[3] = (0, 0)
    assert not is_bijection(bad, 2, 2)


def test_evaluate_prediction_keys():
    gt = _gt_2x2()
    out = evaluate_prediction(gt, gt, 2, 2)
    assert out["placement_acc"] == 1.0
    assert out["neighbor_h_acc"] == 1.0
    assert out["neighbor_v_acc"] == 1.0
    assert out["exact_solve"] == 1
    assert out["n_pieces"] == 4
