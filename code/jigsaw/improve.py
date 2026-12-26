"""Local search repair for a filled jigsaw grid.

Moves
-----
* 2-swap: exchange two pieces; recompute only incident edges.
* 2x2 block: try all 24 permutations of the four pieces in a 2x2 window.
* 3-cycle: optional cyclic permutation of three cells (useful for rows/columns
  that are shifted by one).

The objective is the sum of MGC edge costs over all adjacent cell pairs.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .compat import CompatMatrices, calibrate_directions


@dataclass
class ImproveResult:
    assignment: dict[int, tuple[int, int]]
    initial_cost: float
    final_cost: float
    swaps: int = 0
    block_moves: int = 0
    cycle_moves: int = 0
    passes: int = 0
    status: str = "ok"


def _id_to_idx(C: CompatMatrices) -> dict[int, int]:
    return {pid: i for i, pid in enumerate(C.piece_ids)}


def _to_grid(
    assignment: dict[int, tuple[int, int]], C: CompatMatrices, rows: int, cols: int
) -> dict[tuple[int, int], int]:
    idx = _id_to_idx(C)
    grid: dict[tuple[int, int], int] = {}
    for pid, slot in assignment.items():
        grid[slot] = idx[pid]
    if len(grid) != rows * cols:
        raise ValueError("assignment is not a full grid")
    return grid


def _from_grid(grid: dict[tuple[int, int], int], C: CompatMatrices) -> dict[int, tuple[int, int]]:
    return {C.piece_ids[idx]: slot for slot, idx in grid.items()}


def grid_cost(
    grid: dict[tuple[int, int], int], H: np.ndarray, V: np.ndarray, rows: int, cols: int
) -> float:
    cost = 0.0
    for r in range(rows):
        for c in range(cols):
            i = grid[(r, c)]
            if c + 1 < cols:
                cost += H[i, grid[(r, c + 1)]]
            if r + 1 < rows:
                cost += V[i, grid[(r + 1, c)]]
    return float(cost)


def _incident_edges(
    cells: set[tuple[int, int]], rows: int, cols: int
) -> set[tuple[tuple[int, int], tuple[int, int]]]:
    """Undirected cell pairs incident to any of ``cells``."""
    edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for r, c in cells:
        if c + 1 < cols:
            edges.add(((r, c), (r, c + 1)))
        if c - 1 >= 0:
            edges.add(((r, c - 1), (r, c)))
        if r + 1 < rows:
            edges.add(((r, c), (r + 1, c)))
        if r - 1 >= 0:
            edges.add(((r - 1, c), (r, c)))
    return edges


def _edge_sum(
    grid: dict[tuple[int, int], int],
    edges: set[tuple[tuple[int, int], tuple[int, int]]],
    H: np.ndarray,
    V: np.ndarray,
) -> float:
    total = 0.0
    for a, b in edges:
        ia, ib = grid[a], grid[b]
        if a[0] == b[0]:
            total += H[ia, ib]
        else:
            total += V[ia, ib]
    return float(total)


def _swap_pass(
    grid: dict[tuple[int, int], int],
    H: np.ndarray,
    V: np.ndarray,
    rows: int,
    cols: int,
    *,
    eps: float = 1e-12,
) -> int:
    moves = 0
    slots = [(r, c) for r in range(rows) for c in range(cols)]
    for k in range(len(slots)):
        a = slots[k]
        for b in slots[k + 1 :]:
            if grid[a] == grid[b]:
                continue
            cells = {a, b}
            edges = _incident_edges(cells, rows, cols)
            before = _edge_sum(grid, edges, H, V)
            grid[a], grid[b] = grid[b], grid[a]
            after = _edge_sum(grid, edges, H, V)
            if after < before - eps:
                moves += 1
            else:
                grid[a], grid[b] = grid[b], grid[a]
    return moves


def _block_pass(
    grid: dict[tuple[int, int], int],
    H: np.ndarray,
    V: np.ndarray,
    rows: int,
    cols: int,
    *,
    eps: float = 1e-12,
) -> int:
    moves = 0
    base = [(0, 0), (0, 1), (1, 0), (1, 1)]
    perms = list(itertools.permutations(range(4)))
    for r in range(rows - 1):
        for c in range(cols - 1):
            cells = [(r + dr, c + dc) for dr, dc in base]
            pieces = [grid[s] for s in cells]
            edges = _incident_edges(set(cells), rows, cols)
            before = _edge_sum(grid, edges, H, V)
            best_perm = None
            best_cost = before
            for perm in perms:
                for s, pi in zip(cells, perm):
                    grid[s] = pieces[pi]
                cost = _edge_sum(grid, edges, H, V)
                if cost < best_cost - eps:
                    best_cost = cost
                    best_perm = perm
            # Restore best arrangement (or the original).
            perm = best_perm if best_perm is not None else tuple(range(4))
            for s, pi in zip(cells, perm):
                grid[s] = pieces[pi]
            if best_perm is not None:
                moves += 1
    return moves


def _cycle_pass(
    grid: dict[tuple[int, int], int],
    H: np.ndarray,
    V: np.ndarray,
    rows: int,
    cols: int,
    *,
    eps: float = 1e-12,
    stride: int = 1,
) -> int:
    """3-cycles along rows, columns and small L-shapes."""
    moves = 0
    # horizontal triples
    for r in range(rows):
        for c in range(0, cols - 2, stride):
            cells = [(r, c), (r, c + 1), (r, c + 2)]
            moves += _try_cycle(grid, cells, H, V, rows, cols, eps)
    # vertical triples
    for c in range(cols):
        for r in range(0, rows - 2, stride):
            cells = [(r, c), (r + 1, c), (r + 2, c)]
            moves += _try_cycle(grid, cells, H, V, rows, cols, eps)
    # L-shaped triples
    for r in range(rows - 1):
        for c in range(cols - 1):
            moves += _try_cycle(
                grid, [(r, c), (r, c + 1), (r + 1, c)], H, V, rows, cols, eps
            )
            moves += _try_cycle(
                grid, [(r, c), (r, c + 1), (r + 1, c + 1)], H, V, rows, cols, eps
            )
    return moves


def _try_cycle(
    grid: dict[tuple[int, int], int],
    cells: list[tuple[int, int]],
    H: np.ndarray,
    V: np.ndarray,
    rows: int,
    cols: int,
    eps: float,
) -> int:
    pieces = [grid[s] for s in cells]
    edges = _incident_edges(set(cells), rows, cols)
    before = _edge_sum(grid, edges, H, V)
    best = before
    best_rot = 0
    for rot in (1, 2):
        for k, s in enumerate(cells):
            grid[s] = pieces[(k - rot) % len(cells)]
        cost = _edge_sum(grid, edges, H, V)
        if cost < best - eps:
            best = cost
            best_rot = rot
    for k, s in enumerate(cells):
        grid[s] = pieces[(k - best_rot) % len(cells)]
    return int(best_rot != 0)


def _scale_invariant_penalty(M: np.ndarray) -> np.ndarray:
    """Mutual-best-pointer violation + normalized row/col rank penalty."""
    n = M.shape[0]
    best_out = np.argmin(M, axis=1)
    best_in = np.argmin(M, axis=0)
    # 0-indexed rank along each row and column
    order_r = np.argsort(M, axis=1, kind="stable")
    rank_r = np.empty_like(M, dtype=np.float64)
    rows_idx = np.arange(n)[:, None]
    rank_r[rows_idx, order_r] = np.arange(n)[None, :] / max(1, n - 1)

    order_c = np.argsort(M, axis=0, kind="stable")
    rank_c = np.empty_like(M, dtype=np.float64)
    cols_idx = np.arange(n)[None, :]
    rank_c[order_c, cols_idx] = np.arange(n)[:, None] / max(1, n - 1)

    viol_out = (best_out[:, None] != np.arange(n)[None, :]).astype(np.float64)
    viol_in = (best_in[None, :] != np.arange(n)[:, None]).astype(np.float64)
    return viol_out + viol_in + 0.1 * (rank_r + rank_c)


def cyclic_shift_search(
    assignment: dict[int, tuple[int, int]],
    C: CompatMatrices,
    rows: int,
    cols: int,
    *,
    unary: np.ndarray | None = None,
    unary_weight: float = 1.0,
    calibrate: str | None = "median",
) -> ImproveResult:
    """Enumerate all rows*cols 2D cyclic shifts (torus unwrap) and pick lowest energy.

    Uses scale-invariant mutual-pointer violation + rank-normalized seam cost
    (rather than raw additive MGC sum) so dark/flat border frames do not bias
    the solver toward wrapping high-detail interior seams to the outside.
    """
    H = np.asarray(C.H, dtype=np.float64).copy()
    V = np.asarray(C.V, dtype=np.float64).copy()
    if calibrate:
        H, V = calibrate_directions(H, V, method=calibrate)
    pen_H = _scale_invariant_penalty(H)
    pen_V = _scale_invariant_penalty(V)
    grid = _to_grid(assignment, C, rows, cols)

    def _total_energy(g: dict[tuple[int, int], int]) -> float:
        e = grid_cost(g, pen_H, pen_V, rows, cols)
        if unary is not None and unary_weight != 0.0:
            e += float(unary_weight) * sum(float(unary[idx, r, c]) for (r, c), idx in g.items())
        return e

    initial = _total_energy(grid)
    best_energy = initial
    best_grid = dict(grid)
    for dr in range(rows):
        for dc in range(cols):
            if dr == 0 and dc == 0:
                continue
            rolled = {((r + dr) % rows, (c + dc) % cols): idx for (r, c), idx in grid.items()}
            e = _total_energy(rolled)
            if e < best_energy - 1e-12:
                best_energy = e
                best_grid = rolled
    return ImproveResult(
        assignment=_from_grid(best_grid, C),
        initial_cost=initial,
        final_cost=best_energy,
        passes=1,
        status="cyclic_improved" if best_energy < initial - 1e-12 else "ok",
    )


def local_search(
    assignment: dict[int, tuple[int, int]],
    C: CompatMatrices,
    rows: int,
    cols: int,
    *,
    calibrate: str | None = "median",
    max_passes: int = 20,
    use_blocks: bool = True,
    use_cycles: bool = True,
    use_cyclic: bool = False,
) -> ImproveResult:
    H = np.asarray(C.H, dtype=np.float64).copy()
    V = np.asarray(C.V, dtype=np.float64).copy()
    if calibrate:
        H, V = calibrate_directions(H, V, method=calibrate)
    grid = _to_grid(assignment, C, rows, cols)
    initial = grid_cost(grid, H, V, rows, cols)
    if use_cyclic:
        cyc = cyclic_shift_search(_from_grid(grid, C), C, rows, cols, calibrate=calibrate)
        grid = _to_grid(cyc.assignment, C, rows, cols)
    swaps = blocks = cycles = 0
    passes = 0
    for p in range(max_passes):
        passes = p + 1
        s = _swap_pass(grid, H, V, rows, cols)
        b = _block_pass(grid, H, V, rows, cols) if use_blocks else 0
        c = _cycle_pass(grid, H, V, rows, cols) if use_cycles else 0
        swaps += s
        blocks += b
        cycles += c
        if s + b + c == 0:
            break
    if use_cyclic:
        cyc = cyclic_shift_search(_from_grid(grid, C), C, rows, cols, calibrate=calibrate)
        grid = _to_grid(cyc.assignment, C, rows, cols)
    final = grid_cost(grid, H, V, rows, cols)
    return ImproveResult(
        assignment=_from_grid(grid, C),
        initial_cost=initial,
        final_cost=final,
        swaps=swaps,
        block_moves=blocks,
        cycle_moves=cycles,
        passes=passes,
    )
