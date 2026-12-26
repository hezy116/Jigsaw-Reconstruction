"""Global combinatorial optimization for Type-1 jigsaw puzzles (v2).

Includes:
  - sinkhorn_cost: doubly-stochastic log-cost compatibility
  - loop_boost_compat: 2x2 loop consistency boosting
  - assemble_strip_1d: multi-seed beam + 2-opt solver for 1xK / Kx1 strips
  - assemble_loop_anchored: 2x2-loop-seeded center-outward frontier growth
  - solve_irls_lp: Iteratively Reweighted Least-Squares LP + Hungarian + repair
  - solve_hybrid_v2: diverse candidate pool + unified energy + uncertainty score
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog
from scipy.sparse import coo_matrix

from .assemble import (
    AssemblyResult,
    assemble,
    assemble_pointer,
    pointer_violations,
    solve_portfolio,
)
from .compat import CompatMatrices, calibrate_directions
from .features_v2 import sinkhorn_affinity
from .improve import _scale_invariant_penalty, cyclic_shift_search, grid_cost, local_search
from .lp_solver import LPResult


@dataclass
class HybridResult:
    assignment: dict[int, tuple[int, int]]
    candidates: list[dict[int, tuple[int, int]]]
    candidate_energies: list[float]
    uncertainty: dict[str, float | bool]
    method: str = "hybrid_v2"
    status: str = "ok"


def sinkhorn_cost(
    C: CompatMatrices, *, tau: float | None = None, n_iter: int = 15
) -> CompatMatrices:
    """Convert pairwise costs into doubly-stochastic -log(P) compatibility."""
    PH = sinkhorn_affinity(C.H, tau=tau, n_iter=n_iter)
    PV = sinkhorn_affinity(C.V, tau=tau, n_iter=n_iter)
    H = -np.log(np.clip(PH, 1e-9, 1.0))
    V = -np.log(np.clip(PV, 1e-9, 1.0))
    np.fill_diagonal(H, np.inf)
    np.fill_diagonal(V, np.inf)
    return CompatMatrices(H=H, V=V, piece_ids=list(C.piece_ids), method=f"{C.method}_sinkhorn")


def _find_top_loops(
    H: np.ndarray, V: np.ndarray, top_k: int = 6
) -> tuple[list[tuple[float, int, int, int, int]], np.ndarray, np.ndarray]:
    """Find low-cost 2x2 loops (a, b; c, d) and per-edge best loop scores."""
    n = H.shape[0]
    k = min(top_k, max(1, n - 1))
    order_H = np.argsort(H, axis=1, kind="stable")[:, :k]
    order_V = np.argsort(V, axis=1, kind="stable")[:, :k]

    loop_H = np.full((n, n), np.inf, dtype=np.float64)
    loop_V = np.full((n, n), np.inf, dtype=np.float64)
    loops: list[tuple[float, int, int, int, int]] = []

    for a in range(n):
        b_cands = order_H[a]
        c_cands = order_V[a]
        for b in b_cands:
            b = int(b)
            if b == a or not np.isfinite(H[a, b]):
                continue
            v_b = V[b, :]
            for c in c_cands:
                c = int(c)
                if c == a or c == b or not np.isfinite(V[a, c]):
                    continue
                score_d = v_b + H[c, :]
                score_d[a] = np.inf
                score_d[b] = np.inf
                score_d[c] = np.inf
                d = int(np.argmin(score_d))
                if not np.isfinite(score_d[d]):
                    continue
                L = float((H[a, b] + V[a, c] + V[b, d] + H[c, d]) * 0.25)
                loops.append((L, a, b, c, d))
                if L < loop_H[a, b]:
                    loop_H[a, b] = L
                if L < loop_H[c, d]:
                    loop_H[c, d] = L
                if L < loop_V[a, c]:
                    loop_V[a, c] = L
                if L < loop_V[b, d]:
                    loop_V[b, d] = L

    loops.sort(key=lambda t: t[0])
    return loops, loop_H, loop_V


def loop_boost_compat(
    C: CompatMatrices,
    *,
    top_k: int = 6,
    beta: float = 0.45,
    calibrate: str | None = "median",
) -> CompatMatrices:
    """Boost edges supported by low-cost 2x2 loops."""
    H = np.asarray(C.H, dtype=np.float64).copy()
    V = np.asarray(C.V, dtype=np.float64).copy()
    if calibrate:
        H, V = calibrate_directions(H, V, method=calibrate)
    if C.n < 4:
        return CompatMatrices(H=H, V=V, piece_ids=list(C.piece_ids), method=f"{C.method}_loop")

    _, loop_H, loop_V = _find_top_loops(H, V, top_k=top_k)

    def _blend(base: np.ndarray, lmat: np.ndarray) -> np.ndarray:
        fin = base[np.isfinite(base)]
        cap = float(np.percentile(fin, 90) * 1.5) if fin.size else 5.0
        l_filled = np.where(np.isfinite(lmat), lmat, cap)
        out = (1.0 - beta) * base + beta * l_filled
        np.fill_diagonal(out, np.inf)
        return out

    return CompatMatrices(
        H=_blend(H, loop_H),
        V=_blend(V, loop_V),
        piece_ids=list(C.piece_ids),
        method=f"{C.method}_loop",
    )


def assemble_strip_1d(
    C: CompatMatrices,
    rows: int,
    cols: int,
    *,
    unary: np.ndarray | None = None,
    unary_weight: float = 0.0,
    beam_width: int = 128,
    calibrate: str | None = "median",
) -> AssemblyResult:
    """Dedicated multi-seed beam + 2-opt + cyclic solver for 1D strips (1xK or Kx1)."""
    n = C.n
    if rows * cols != n:
        raise ValueError(f"grid {rows}x{cols} != {n}")
    if rows != 1 and cols != 1:
        raise ValueError("assemble_strip_1d expects rows==1 or cols==1")

    H, V = np.asarray(C.H, dtype=np.float64).copy(), np.asarray(C.V, dtype=np.float64).copy()
    if calibrate:
        H, V = calibrate_directions(H, V, method=calibrate)
    is_horiz = rows == 1
    M = H if is_horiz else V
    pen = _scale_invariant_penalty(M)
    comb = 0.5 * M + pen
    np.fill_diagonal(comb, np.inf)

    order = np.argsort(comb, axis=1, kind="stable")
    k_branch = min(6, max(1, n - 1))

    # Multi-seed beam search over sequences of length n
    states: list[tuple[float, list[int], frozenset[int]]] = []
    for s in range(n):
        u_cost = float(unary_weight * unary[s, 0, 0]) if (unary is not None and unary_weight != 0.0) else 0.0
        states.append((u_cost, [s], frozenset([s])))

    for step in range(1, n):
        nxt: list[tuple[float, list[int], frozenset[int]]] = []
        r_pos, c_pos = (0, step) if is_horiz else (step, 0)
        for score, path, used in states:
            last = path[-1]
            added = 0
            for j in order[last]:
                j = int(j)
                if j in used:
                    continue
                u_cost = float(unary_weight * unary[j, r_pos, c_pos]) if (unary is not None and unary_weight != 0.0) else 0.0
                nxt.append((score + float(comb[last, j]) + u_cost, path + [j], used | {j}))
                added += 1
                if added >= k_branch:
                    break
            if added == 0:
                rem = [j for j in range(n) if j not in used]
                if rem:
                    j = min(rem, key=lambda x: comb[last, x])
                    u_cost = float(unary_weight * unary[j, r_pos, c_pos]) if (unary is not None and unary_weight != 0.0) else 0.0
                    nxt.append((score + float(comb[last, j]) + u_cost, path + [j], used | {j}))
        nxt.sort(key=lambda t: t[0])
        states = nxt[:beam_width]

    best_path = states[0][1]

    def _seq_cost(seq: list[int]) -> float:
        e = sum(float(comb[seq[t], seq[t + 1]]) for t in range(n - 1))
        if unary is not None and unary_weight != 0.0:
            for t, idx in enumerate(seq):
                r_p, c_p = (0, t) if is_horiz else (t, 0)
                e += float(unary_weight * unary[idx, r_p, c_p])
        return e

    # 1D cyclic shift + adjacent swap polish
    best_e = _seq_cost(best_path)
    for shift in range(1, n):
        cand = best_path[shift:] + best_path[:shift]
        ce = _seq_cost(cand)
        if ce < best_e - 1e-12:
            best_e = ce
            best_path = cand

    improved = True
    while improved:
        improved = False
        for i in range(n):
            for j in range(i + 1, n):
                cand = list(best_path)
                cand[i], cand[j] = cand[j], cand[i]
                ce = _seq_cost(cand)
                if ce < best_e - 1e-12:
                    best_e = ce
                    best_path = cand
                    improved = True

    assignment = {
        C.piece_ids[idx]: ((0, t) if is_horiz else (t, 0))
        for t, idx in enumerate(best_path)
    }
    return AssemblyResult(
        assignment=assignment,
        status="ok",
        conflicts=0,
        n_clusters=1,
        cluster_sizes=[n],
        method="strip_1d",
    )


def assemble_loop_anchored(
    C: CompatMatrices,
    rows: int,
    cols: int,
    *,
    unary: np.ndarray | None = None,
    unary_weight: float = 0.0,
    top_seeds: int = 8,
    calibrate: str | None = "median",
) -> AssemblyResult:
    """Grow a grid outward from top 2x2 loop anchors, prioritizing 2+ neighbor slots."""
    n = C.n
    if rows * cols != n:
        raise ValueError(f"grid {rows}x{cols} != {n}")
    if rows == 1 or cols == 1:
        return assemble_strip_1d(C, rows, cols, unary=unary, unary_weight=unary_weight, calibrate=calibrate)

    H = np.asarray(C.H, dtype=np.float64).copy()
    V = np.asarray(C.V, dtype=np.float64).copy()
    if calibrate:
        H, V = calibrate_directions(H, V, method=calibrate)
    pen_H = _scale_invariant_penalty(H)
    pen_V = _scale_invariant_penalty(V)

    loops, _, _ = _find_top_loops(H, V, top_k=6)
    if not loops:
        return solve_portfolio(C, rows, cols, calibrate=calibrate, cyclic_repair=True)

    best_energy = np.inf
    best_assign: dict[int, tuple[int, int]] | None = None

    for _, a, b, c, d in loops[:top_seeds]:
        grid: dict[tuple[int, int], int] = {(0, 0): a, (0, 1): b, (1, 0): c, (1, 1): d}
        used = {a, b, c, d}
        rmin, rmax, cmin, cmax = 0, 1, 0, 1

        while len(used) < n:
            # Collect valid frontier empty slots within (rows, cols) bounding box
            frontier: dict[tuple[int, int], list[tuple[str, int]]] = {}
            for (r, c_pos) in grid:
                for dr, dc, kind in ((0, 1, "H_l"), (0, -1, "H_r"), (1, 0, "V_u"), (-1, 0, "V_d")):
                    nr, nc = r + dr, c_pos + dc
                    if (nr, nc) in grid:
                        continue
                    if max(rmax, nr) - min(rmin, nr) + 1 > rows:
                        continue
                    if max(cmax, nc) - min(cmin, nc) + 1 > cols:
                        continue
                    frontier.setdefault((nr, nc), []).append((kind, grid[(r, c_pos)]))

            if not frontier:
                break

            # Prefer slots with most placed neighbors (2+ constraints first)
            max_deg = max(len(nb) for nb in frontier.values())
            cand_slots = [s for s, nb in frontier.items() if len(nb) == max_deg]

            best_move: tuple[float, tuple[int, int], int] | None = None
            unplaced = [idx for idx in range(n) if idx not in used]
            unplaced_arr = np.asarray(unplaced, dtype=np.int64)

            for slot in cand_slots:
                nbs = frontier[slot]
                total_cost = np.zeros(len(unplaced_arr), dtype=np.float64)
                for kind, nb_idx in nbs:
                    if kind == "H_l":
                        total_cost += H[nb_idx, unplaced_arr] + 0.5 * pen_H[nb_idx, unplaced_arr]
                    elif kind == "H_r":
                        total_cost += H[unplaced_arr, nb_idx] + 0.5 * pen_H[unplaced_arr, nb_idx]
                    elif kind == "V_u":
                        total_cost += V[nb_idx, unplaced_arr] + 0.5 * pen_V[nb_idx, unplaced_arr]
                    else:
                        total_cost += V[unplaced_arr, nb_idx] + 0.5 * pen_V[unplaced_arr, nb_idx]
                k_min = int(np.argmin(total_cost))
                avg_cost = float(total_cost[k_min]) / len(nbs)
                key = (avg_cost, slot, int(unplaced_arr[k_min]))
                if best_move is None or key < best_move:
                    best_move = key

            if best_move is None:
                break
            _, slot, chosen = best_move
            grid[slot] = chosen
            used.add(chosen)
            rmin = min(rmin, slot[0])
            rmax = max(rmax, slot[0])
            cmin = min(cmin, slot[1])
            cmax = max(cmax, slot[1])

        # Normalize to [0..rows-1] x [0..cols-1]
        norm_grid = {(r - rmin, c_p - cmin): idx for (r, c_p), idx in grid.items()}
        if len(norm_grid) < n:
            empty = [(r, c_p) for r in range(rows) for c_p in range(cols) if (r, c_p) not in norm_grid]
            rest = [idx for idx in range(n) if idx not in used]
            for s, idx in zip(empty, rest):
                norm_grid[s] = idx

        assign = {C.piece_ids[idx]: slot for slot, idx in norm_grid.items()}
        cyc = cyclic_shift_search(assign, C, rows, cols, unary=unary, unary_weight=unary_weight, calibrate=calibrate)
        imp = local_search(cyc.assignment, C, rows, cols, calibrate=calibrate, max_passes=6, use_blocks=True, use_cycles=False)
        cyc2 = cyclic_shift_search(imp.assignment, C, rows, cols, unary=unary, unary_weight=unary_weight, calibrate=calibrate)
        if cyc2.final_cost < best_energy:
            best_energy = cyc2.final_cost
            best_assign = cyc2.assignment

    if best_assign is None:
        return solve_portfolio(C, rows, cols, calibrate=calibrate, cyclic_repair=True)

    return AssemblyResult(
        assignment=best_assign,
        status="ok",
        conflicts=0,
        n_clusters=1,
        cluster_sizes=[n],
        method="loop_anchored",
    )


def solve_irls_lp(
    C: CompatMatrices,
    rows: int,
    cols: int,
    *,
    n_iters: int = 4,
    top_k: int = 2,
    delta: float = 0.1,
    unary: np.ndarray | None = None,
    unary_weight: float = 0.0,
    calibrate: str | None = "median",
) -> LPResult:
    """Iteratively Reweighted Least-Squares Position LP + Hungarian + repair."""
    n = C.n
    if rows * cols != n:
        raise ValueError(f"grid {rows}x{cols} != {n}")
    if rows == 1 or cols == 1:
        st = assemble_strip_1d(C, rows, cols, unary=unary, unary_weight=unary_weight, calibrate=calibrate)
        return LPResult(assignment=st.assignment, status="strip_1d")

    C_boost = loop_boost_compat(C, top_k=6, beta=0.45, calibrate=calibrate)
    H = C_boost.H
    V = C_boost.V

    eps = 1e-9
    matches_dict: dict[tuple[int, int, int, int], float] = {}
    for i in range(n):
        for M, dx, dy in ((H, 1, 0), (V, 0, 1)):
            order = np.argsort(M[i, :], kind="stable")
            for j in order[:top_k]:
                j = int(j)
                if i == j or not np.isfinite(M[i, j]):
                    continue
                row_s = np.sort(M[i, :])
                col_s = np.sort(M[:, j])
                alt_i = float(row_s[1]) if len(row_s) > 1 else float(row_s[0])
                alt_j = float(col_s[1]) if len(col_s) > 1 else float(col_s[0])
                w0 = float(np.clip(min(alt_i, alt_j) / (float(M[i, j]) + eps), 0.1, 10.0))
                key = (i, j, dx, dy)
                if key not in matches_dict or w0 > matches_dict[key]:
                    matches_dict[key] = w0

    matches = [(i, j, dx, dy, w0) for (i, j, dx, dy), w0 in matches_dict.items()]
    m = len(matches)
    if m == 0:
        fb = assemble_loop_anchored(C, rows, cols, unary=unary, unary_weight=unary_weight, calibrate=calibrate)
        return LPResult(fb.assignment, "irls_fallback", fallback=True)

    nv = 2 * n + 2 * m
    rows_ub, cols_ub, data_ub, b_ub = [], [], [], []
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
    for km, (i, j, dx, dy, _) in enumerate(matches):
        ix, iy, jx, jy = i, n + i, j, n + j
        hx, hy = hx_off + km, hy_off + km
        add_row([(hx, -1.0), (jx, 1.0), (ix, -1.0)], dx)
        add_row([(hx, -1.0), (jx, -1.0), (ix, 1.0)], -dx)
        add_row([(hy, -1.0), (jy, 1.0), (iy, -1.0)], dy)
        add_row([(hy, -1.0), (jy, -1.0), (iy, 1.0)], -dy)

    A_ub = coo_matrix((data_ub, (rows_ub, cols_ub)), shape=(row_ub, nv)).tocsr()

    # Mean-centering equality constraints
    aeq_r, aeq_c, aeq_d = [], [], []
    for idx in range(n):
        aeq_r.append(0); aeq_c.append(idx); aeq_d.append(1.0)
        aeq_r.append(1); aeq_c.append(n + idx); aeq_d.append(1.0)
    b_eq = np.array([rows * cols * (cols - 1) / 2.0, cols * rows * (rows - 1) / 2.0])
    A_eq = coo_matrix((aeq_d, (aeq_r, aeq_c)), shape=(2, nv)).tocsr()

    max_span = float(max(rows, cols) * 2)
    bounds = (
        [(0.0, float(cols - 1))] * n
        + [(0.0, float(rows - 1))] * n
        + [(0.0, max_span)] * (2 * m)
    )

    weights = np.array([w0 for *_, w0 in matches], dtype=np.float64)
    x_sol = y_sol = None
    last_obj = np.nan

    for _ in range(n_iters):
        c = np.zeros(nv, dtype=np.float64)
        c[hx_off : hx_off + m] = weights
        c[hy_off : hy_off + m] = weights
        res = linprog(c, A_ub=A_ub, b_ub=np.array(b_ub), A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not res.success:
            break
        x_sol = res.x[:n]
        y_sol = res.x[n : 2 * n]
        last_obj = float(res.fun)
        # Reweight by L1 residual (IRLS)
        for km, (i, j, dx, dy, w0) in enumerate(matches):
            r_e = abs(x_sol[j] - x_sol[i] - dx) + abs(y_sol[j] - y_sol[i] - dy)
            weights[km] = float(np.clip(w0 / (r_e + delta), 0.01, 20.0))

    if x_sol is None or y_sol is None:
        fb = assemble_loop_anchored(C, rows, cols, unary=unary, unary_weight=unary_weight, calibrate=calibrate)
        return LPResult(fb.assignment, "irls_failed", fallback=True)

    slots = [(r, c_p) for r in range(rows) for c_p in range(cols)]
    cost_mat = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        for s_idx, (r, c_p) in enumerate(slots):
            val = abs(x_sol[i] - c_p) + abs(y_sol[i] - r)
            if unary is not None and unary_weight != 0.0:
                val += float(unary_weight) * float(unary[i, r, c_p])
            cost_mat[i, s_idx] = val
    rr, cc = linear_sum_assignment(cost_mat)
    assign = {C.piece_ids[i]: slots[s_idx] for i, s_idx in zip(rr, cc)}
    cyc = cyclic_shift_search(assign, C, rows, cols, unary=unary, unary_weight=unary_weight, calibrate=calibrate)
    imp = local_search(cyc.assignment, C, rows, cols, calibrate=calibrate, max_passes=10, use_blocks=True, use_cycles=True)
    cyc2 = cyclic_shift_search(imp.assignment, C, rows, cols, unary=unary, unary_weight=unary_weight, calibrate=calibrate)

    return LPResult(
        assignment=cyc2.assignment,
        status="ok",
        objective=last_obj,
        n_matches=m,
        rounded_cost=cyc.initial_cost,
        refined_cost=cyc2.final_cost,
        used_refined=True,
    )


def compute_uncertainty(
    C: CompatMatrices,
    assignment: dict[int, tuple[int, int]],
    rows: int,
    cols: int,
    top2_energy_gap: float = 0.0,
) -> dict[str, float | bool]:
    """Compute unsupervised confidence/uncertainty diagnostics for a candidate grid."""
    H, V = calibrate_directions(C.H, C.V, method="median")
    idx_map = {pid: i for i, pid in enumerate(C.piece_ids)}
    grid = {slot: idx_map[pid] for pid, slot in assignment.items()}
    best_r = np.argmin(H, axis=1)
    best_l = np.argmin(H, axis=0)
    best_d = np.argmin(V, axis=1)
    best_u = np.argmin(V, axis=0)

    n = C.n
    part_H = np.partition(H, min(1, n - 1), axis=1)[:, min(1, n - 1)]
    part_V = np.partition(V, min(1, n - 1), axis=1)[:, min(1, n - 1)]

    n_edges = 0
    ptr_viol = 0
    mut_viol = 0
    margins: list[float] = []

    for r in range(rows):
        for c in range(cols):
            i = grid[(r, c)]
            if c + 1 < cols:
                j = grid[(r, c + 1)]
                n_edges += 1
                if int(best_r[i]) != j:
                    ptr_viol += 1
                if int(best_r[i]) != j or int(best_l[j]) != i:
                    mut_viol += 1
                margins.append(float((part_H[i] - H[i, j]) / (part_H[i] + 1e-6)))
            if r + 1 < rows:
                j = grid[(r + 1, c)]
                n_edges += 1
                if int(best_d[i]) != j:
                    ptr_viol += 1
                if int(best_d[i]) != j or int(best_u[j]) != i:
                    mut_viol += 1
                margins.append(float((part_V[i] - V[i, j]) / (part_V[i] + 1e-6)))

    ptr_rate = ptr_viol / max(1, n_edges)
    mut_rate = mut_viol / max(1, n_edges)
    mean_margin = float(np.mean(margins)) if margins else 0.0
    is_low = bool(ptr_rate > 0.05 or mut_rate > 0.12)
    return {
        "pointer_viol_rate": float(ptr_rate),
        "mutual_viol_rate": float(mut_rate),
        "mean_seam_margin": mean_margin,
        "top2_energy_gap": float(top2_energy_gap),
        "is_low_confidence": is_low,
    }


def solve_hybrid_v2(
    C: CompatMatrices,
    rows: int,
    cols: int,
    *,
    unary: np.ndarray | None = None,
    unary_weight: float = 0.0,
    top_k_candidates: int = 4,
    calibrate: str | None = "median",
) -> HybridResult:
    """Diverse global candidate pool + unified unsupervised energy + uncertainty."""
    n = C.n
    H_cal, V_cal = calibrate_directions(C.H, C.V, method=calibrate or "median")
    pen_H = _scale_invariant_penalty(H_cal)
    pen_V = _scale_invariant_penalty(V_cal)
    idx_map = {pid: i for i, pid in enumerate(C.piece_ids)}

    def _energy(assign: dict[int, tuple[int, int]]) -> float:
        g = {slot: idx_map[pid] for pid, slot in assign.items()}
        e = grid_cost(g, pen_H, pen_V, rows, cols) + 0.5 * grid_cost(g, H_cal, V_cal, rows, cols)
        if unary is not None and unary_weight != 0.0:
            e += float(unary_weight) * sum(float(unary[idx, r, c]) for (r, c), idx in g.items())
        return float(e)

    raw_candidates: list[dict[int, tuple[int, int]]] = []

    if rows == 1 or cols == 1:
        C_sink = sinkhorn_cost(C)
        for C_use in (C, C_sink):
            st = assemble_strip_1d(C_use, rows, cols, unary=unary, unary_weight=unary_weight, calibrate=calibrate)
            raw_candidates.append(st.assignment)
    else:
        C_loop = loop_boost_compat(C, top_k=6, beta=0.45, calibrate=calibrate)
        C_sink = sinkhorn_cost(C)
        # 1. Pointer
        for C_use in (C, C_loop):
            ptr = assemble_pointer(C_use, rows, cols, calibrate=calibrate)
            if ptr is not None:
                raw_candidates.append(ptr.assignment)
        # 2. Loop-anchored center-outward
        for C_use in (C_loop, C_sink):
            la = assemble_loop_anchored(C_use, rows, cols, unary=unary, unary_weight=unary_weight, calibrate=calibrate)
            raw_candidates.append(la.assignment)
        # 3. Portfolio
        pf = solve_portfolio(C_loop, rows, cols, calibrate=calibrate, cyclic_repair=True)
        raw_candidates.append(pf.assignment)
        # 4. IRLS-LP (when N <= 120)
        if n <= 120:
            lp_res = solve_irls_lp(C, rows, cols, unary=unary, unary_weight=unary_weight, calibrate=calibrate)
            raw_candidates.append(lp_res.assignment)

    # Refine with cyclic shift and deduplicate
    scored: list[tuple[float, dict[int, tuple[int, int]]]] = []
    seen_sigs: set[tuple[tuple[int, int], ...]] = set()
    ordered_pids = sorted(C.piece_ids)

    def _add_candidate(assign: dict[int, tuple[int, int]]) -> None:
        sig = tuple(assign[p] for p in ordered_pids)
        if sig in seen_sigs:
            return
        seen_sigs.add(sig)
        scored.append((_energy(assign), assign))

    for cand in raw_candidates:
        cyc = cyclic_shift_search(cand, C, rows, cols, unary=unary, unary_weight=unary_weight, calibrate=calibrate)
        _add_candidate(cyc.assignment)

    scored.sort(key=lambda t: t[0])
    best_e, best_assign = scored[0]

    # Ensure up to top_k_candidates distinct candidates (fill with distinct cyclic shifts if needed)
    if len(scored) < top_k_candidates and rows * cols > 1:
        shift_cands = []
        for dr in range(rows):
            for dc in range(cols):
                if dr == 0 and dc == 0:
                    continue
                rolled = {pid: ((r + dr) % rows, (c_p + dc) % cols) for pid, (r, c_p) in best_assign.items()}
                shift_cands.append((_energy(rolled), rolled))
        shift_cands.sort(key=lambda t: t[0])
        for _, rolled in shift_cands:
            _add_candidate(rolled)
            if len(scored) >= top_k_candidates:
                break
        scored.sort(key=lambda t: t[0])

    top_cands = [a for _, a in scored[:top_k_candidates]]
    top_energies = [e for e, _ in scored[:top_k_candidates]]
    gap_top2 = float(top_energies[1] - top_energies[0]) if len(top_energies) >= 2 else 0.0
    unc = compute_uncertainty(C, best_assign, rows, cols, top2_energy_gap=gap_top2)

    return HybridResult(
        assignment=best_assign,
        candidates=top_cands,
        candidate_energies=top_energies,
        uncertainty=unc,
        method="hybrid_v2",
        status="ok",
    )
