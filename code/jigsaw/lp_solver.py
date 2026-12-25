"""Global optimization for Type-1 jigsaw puzzles.

Two methods:

* ``solve_lp``: Yu, Russell & Agapito (BMVC 2016) style **position LP**.
  Piece positions are continuous; active matches pull relative positions
  toward the required grid offsets.  The LP is rounded to a permutation with
  the Hungarian algorithm and optionally repaired by local search.
* ``solve_milp_4x5``: exact QAP MILP for 4x5 (20 pieces), used only as an
  optimality reference for the pairwise surrogate objective.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, linprog, milp
from scipy.sparse import coo_matrix

from .assemble import AssemblyResult, solve_portfolio
from .compat import CompatMatrices, calibrate_directions
from .improve import grid_cost, local_search


@dataclass
class LPResult:
    assignment: dict[int, tuple[int, int]]
    status: str
    objective: float = np.nan
    n_matches: int = 0
    rounded_cost: float = np.nan
    refined_cost: float = np.nan
    used_refined: bool = False
    fallback: bool = False
    milp_gap: float = np.nan
    milp_status: int | None = None


def _topk_matches(
    H: np.ndarray, V: np.ndarray, k: int
) -> list[tuple[float, float, int, int, int, int]]:
    """Return active matches ``(D, weight, i, j, dx, dy)``.

    Only right/down matches are generated; a left/up join is the same physical
    seam and is represented by the reverse pair.
    """
    n = H.shape[0]
    eps = 1e-9
    matches: dict[tuple[int, int, int, int], tuple[float, float]] = {}

    def add(D: np.ndarray, direction: str, i: int, j: int) -> None:
        if i == j or not np.isfinite(D[i, j]):
            return
        row = np.sort(D[i, :])
        col = np.sort(D[:, j])
        alt_i = float(row[1]) if len(row) > 1 else float(row[0])
        alt_j = float(col[1]) if len(col) > 1 else float(col[0])
        # The second-best may be the same pair in degenerate cases; add eps.
        w = min(alt_i, alt_j) / (float(D[i, j]) + eps)
        w = float(np.clip(w, 0.05, 10.0))
        dx, dy = (1, 0) if direction == "right" else (0, 1)
        key = (i, j, dx, dy)
        if key not in matches or D[i, j] < matches[key][0]:
            matches[key] = (float(D[i, j]), w)

    for i in range(n):
        order_r = np.argsort(H[i, :], kind="stable")
        for j in order_r[:k]:
            add(H, "right", i, int(j))
        order_d = np.argsort(V[i, :], kind="stable")
        for j in order_d[:k]:
            add(V, "down", i, int(j))

    return [(D, w, i, j, dx, dy) for (i, j, dx, dy), (D, w) in matches.items()]


def solve_lp(
    C: CompatMatrices,
    rows: int,
    cols: int,
    *,
    top_k: int = 3,
    calibrate: str | None = "median",
    refine: bool = True,
    fallback: bool = True,
) -> LPResult:
    H = np.asarray(C.H, dtype=np.float64).copy()
    V = np.asarray(C.V, dtype=np.float64).copy()
    if calibrate:
        H, V = calibrate_directions(H, V, method=calibrate)
    n = C.n
    if rows * cols != n:
        raise ValueError(f"grid {rows}x{cols} != {n} pieces")

    matches = _topk_matches(H, V, top_k)
    m = len(matches)
    if m == 0:
        if fallback:
            res = solve_portfolio(C, rows, cols, calibrate=calibrate)
            return LPResult(res.assignment, "lp_fallback", fallback=True)
        raise RuntimeError("no active matches")

    # Variables: x[0:n], y[n:2n], hx[2n:2n+m], hy[2n+m:2n+2m]
    nv = 2 * n + 2 * m
    c = np.zeros(nv)
    rows_ub: list[int] = []
    cols_ub: list[int] = []
    data_ub: list[float] = []
    b_ub: list[float] = []
    row_ub = 0

    def add_row(entries: list[tuple[int, float]], rhs: float) -> None:
        nonlocal row_ub
        for col_idx, val in entries:
            rows_ub.append(row_ub)
            cols_ub.append(int(col_idx))
            data_ub.append(float(val))
        b_ub.append(float(rhs))
        row_ub += 1

    hx_off = 2 * n
    hy_off = 2 * n + m
    for k_m, (D, w, i, j, dx, dy) in enumerate(matches):
        c[hx_off + k_m] = w
        c[hy_off + k_m] = w
        ix, iy, jx, jy = i, n + i, j, n + j
        hx = hx_off + k_m
        hy = hy_off + k_m
        # hx >=  x_j - x_i - dx  ->  -hx + x_j - x_i <= dx
        add_row([(hx, -1.0), (jx, 1.0), (ix, -1.0)], dx)
        # hx >= -x_j + x_i + dx  ->  -hx - x_j + x_i <= -dx
        add_row([(hx, -1.0), (jx, -1.0), (ix, 1.0)], -dx)
        # hy >=  y_j - y_i - dy
        add_row([(hy, -1.0), (jy, 1.0), (iy, -1.0)], dy)
        # hy >= -y_j + y_i + dy
        add_row([(hy, -1.0), (jy, -1.0), (iy, 1.0)], -dy)

    A_ub = coo_matrix((data_ub, (rows_ub, cols_ub)), shape=(row_ub, nv)).tocsr()

    # Center the layout: the true grid has mean column (C-1)/2 and mean row
    # (R-1)/2.  This removes the translation nullspace without pinning an
    # arbitrary piece.
    aeq_r: list[int] = []
    aeq_c: list[int] = []
    aeq_d: list[float] = []
    b_eq: list[float] = []
    for idx in range(n):
        aeq_r.append(0)
        aeq_c.append(idx)
        aeq_d.append(1.0)
    b_eq.append(rows * cols * (cols - 1) / 2.0)
    for idx in range(n):
        aeq_r.append(1)
        aeq_c.append(n + idx)
        aeq_d.append(1.0)
    b_eq.append(cols * rows * (rows - 1) / 2.0)
    A_eq = coo_matrix((aeq_d, (aeq_r, aeq_c)), shape=(2, nv)).tocsr()

    M = float(max(rows, cols) * 4)
    bounds = (
        [(-M, M)] * (2 * n)
        + [(0.0, 4 * M)] * (2 * m)
    )
    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=np.array(b_ub),
        A_eq=A_eq,
        b_eq=np.array(b_eq),
        bounds=bounds,
        method="highs",
    )
    if not res.success:
        if fallback:
            fb = solve_portfolio(C, rows, cols, calibrate=calibrate)
            return LPResult(
                fb.assignment, f"lp_failed:{res.status}", fallback=True
            )
        raise RuntimeError(f"LP failed: {res.status} {res.message}")

    x = res.x[:n]
    y = res.x[n : 2 * n]
    # Hungarian rounding: piece i -> grid cell.
    slots = [(r, c) for r in range(rows) for c in range(cols)]
    cost = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        for s, (r, cc) in enumerate(slots):
            cost[i, s] = abs(x[i] - cc) + abs(y[i] - r)
    rr, cc = linear_sum_assignment(cost)
    grid = {slots[s]: C.piece_ids[i] for i, s in zip(rr, cc)}
    assignment = {pid: slot for slot, pid in grid.items()}
    rounded_cost = _assignment_cost(assignment, C, rows, cols)

    used_refined = False
    refined_cost = rounded_cost
    if refine:
        imp = local_search(assignment, C, rows, cols, calibrate=calibrate)
        refined_cost = imp.final_cost
        if refined_cost < rounded_cost:
            assignment = imp.assignment
            used_refined = True

    return LPResult(
        assignment=assignment,
        status="ok",
        objective=float(res.fun),
        n_matches=m,
        rounded_cost=rounded_cost,
        refined_cost=refined_cost,
        used_refined=used_refined,
    )


def _assignment_cost(
    assignment: dict[int, tuple[int, int]], C: CompatMatrices, rows: int, cols: int
) -> float:
    H = np.asarray(C.H, dtype=np.float64)
    V = np.asarray(C.V, dtype=np.float64)
    Hc, Vc = calibrate_directions(H, V, method="median")
    idx = {pid: i for i, pid in enumerate(C.piece_ids)}
    grid = {slot: idx[pid] for pid, slot in assignment.items()}
    return grid_cost(grid, Hc, Vc, rows, cols)


def solve_milp_4x5(
    C: CompatMatrices,
    *,
    time_limit: float = 60.0,
    mip_rel_gap: float = 0.0,
    calibrate: str | None = "median",
) -> LPResult:
    """Exact QAP MILP for a 4x5 grid (N=20)."""
    rows, cols = 4, 5
    n = C.n
    if (rows, cols) != (4, 5) or n != 20:
        raise ValueError("solve_milp_4x5 expects 4x5 / 20 pieces")
    H = np.asarray(C.H, dtype=np.float64).copy()
    V = np.asarray(C.V, dtype=np.float64).copy()
    if calibrate:
        H, V = calibrate_directions(H, V, method=calibrate)

    n_slots = rows * cols
    # x variables: piece i at slot p -> i*n_slots + p
    n_x = n * n_slots
    # y variables for each directed adjacent slot pair and ordered piece pair
    slot_pairs: list[tuple[int, int, str]] = []
    for r in range(rows):
        for c in range(cols):
            p = r * cols + c
            if c + 1 < cols:
                slot_pairs.append((p, p + 1, "H"))
            if r + 1 < rows:
                slot_pairs.append((p, p + cols, "V"))
    y_index: dict[tuple[int, int, int, int, str], int] = {}
    y_cost: list[float] = []
    for p, q, kind in slot_pairs:
        M = H if kind == "H" else V
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                y_index[(p, q, i, j)] = n_x + len(y_cost)
                y_cost.append(float(M[i, j]))
    n_y = len(y_cost)
    nv = n_x + n_y

    c = np.zeros(nv)
    c[n_x:] = y_cost

    # Constraints
    lb: list[float] = []
    ub: list[float] = []
    ri: list[int] = []
    ci: list[int] = []
    vals: list[float] = []
    row = 0

    def add(entries: list[tuple[int, float]], lo: float, hi: float) -> None:
        nonlocal row
        for col_idx, val in entries:
            ri.append(row)
            ci.append(int(col_idx))
            vals.append(float(val))
        lb.append(float(lo))
        ub.append(float(hi))
        row += 1

    # each piece exactly once
    for i in range(n):
        add(
            [(i * n_slots + p, 1.0) for p in range(n_slots)],
            1.0,
            1.0,
        )
    # each slot exactly one piece
    for p in range(n_slots):
        add(
            [(i * n_slots + p, 1.0) for i in range(n)],
            1.0,
            1.0,
        )
    # y = x_i,p * x_j,q linearization
    for (p, q, kind), _ in [((p, q, k), 0) for p, q, k in slot_pairs]:
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                y = y_index[(p, q, i, j)]
                xip = i * n_slots + p
                xjq = j * n_slots + q
                add([(y, 1.0), (xip, -1.0)], -np.inf, 0.0)
                add([(y, 1.0), (xjq, -1.0)], -np.inf, 0.0)
                add([(y, -1.0), (xip, 1.0), (xjq, 1.0)], -np.inf, 1.0)

    A = coo_matrix((vals, (ri, ci)), shape=(row, nv)).tocsr()
    constraints = LinearConstraint(A, np.array(lb), np.array(ub))
    integrality = np.zeros(nv)
    integrality[:n_x] = 1
    bounds = Bounds(np.zeros(nv), np.ones(nv))
    res = milp(
        c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": float(time_limit), "mip_rel_gap": float(mip_rel_gap)},
    )
    if res.x is None:
        raise RuntimeError(f"MILP failed: {res.status} {res.message}")
    x = res.x[:n_x]
    assignment: dict[int, tuple[int, int]] = {}
    for p in range(n_slots):
        for i in range(n):
            if x[i * n_slots + p] > 0.5:
                r, cc = divmod(p, cols)
                assignment[C.piece_ids[i]] = (r, cc)
    gap = getattr(res, "mip_gap", None)
    gap = float(gap) if gap is not None else np.nan
    return LPResult(
        assignment=assignment,
        status="milp_ok" if res.status == 0 else f"milp_status_{res.status}",
        objective=float(res.fun) if res.fun is not None else np.nan,
        n_matches=n_y,
        milp_gap=gap,
        milp_status=int(res.status),
    )
