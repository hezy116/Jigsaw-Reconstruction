from jigsaw.compat import mgc_matrices
from jigsaw.io import DEFAULT_DATA_ROOT, load_puzzle
from jigsaw.lp_solver import solve_lp
from jigsaw.metrics import is_bijection


def test_lp_returns_bijection():
    puzzle = load_puzzle(DEFAULT_DATA_ROOT, "435617_4x5")
    C = mgc_matrices(puzzle.images, piece_ids=puzzle.piece_ids)
    res = solve_lp(C, puzzle.meta.rows, puzzle.meta.cols)
    assert is_bijection(res.assignment, puzzle.meta.rows, puzzle.meta.cols)
    assert res.status in {"ok", "lp_fallback"} or res.status.startswith("lp_")
