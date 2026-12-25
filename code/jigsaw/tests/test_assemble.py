from jigsaw.assemble import assemble_pointer, solve_portfolio
from jigsaw.compat import mgc_matrices
from jigsaw.evaluate import load_ground_truth
from jigsaw.io import DEFAULT_DATA_ROOT, load_puzzle
from jigsaw.metrics import evaluate_prediction, is_bijection


def test_pointer_exact_on_small_puzzle():
    puzzle = load_puzzle(DEFAULT_DATA_ROOT, "435617_4x5")
    gt = load_ground_truth(DEFAULT_DATA_ROOT)[puzzle.meta.puzzle_id]
    C = mgc_matrices(puzzle.images, piece_ids=puzzle.piece_ids)
    res = assemble_pointer(C, puzzle.meta.rows, puzzle.meta.cols)
    assert res is not None
    assert is_bijection(res.assignment, puzzle.meta.rows, puzzle.meta.cols)
    m = evaluate_prediction(res.assignment, gt, puzzle.meta.rows, puzzle.meta.cols)
    assert m["exact_solve"] == 1


def test_portfolio_is_valid_and_exact_on_small_puzzle():
    puzzle = load_puzzle(DEFAULT_DATA_ROOT, "435617_4x5")
    gt = load_ground_truth(DEFAULT_DATA_ROOT)[puzzle.meta.puzzle_id]
    C = mgc_matrices(puzzle.images, piece_ids=puzzle.piece_ids)
    res = solve_portfolio(C, puzzle.meta.rows, puzzle.meta.cols)
    assert is_bijection(res.assignment, puzzle.meta.rows, puzzle.meta.cols)
    m = evaluate_prediction(res.assignment, gt, puzzle.meta.rows, puzzle.meta.cols)
    assert m["placement_acc"] == 1.0
