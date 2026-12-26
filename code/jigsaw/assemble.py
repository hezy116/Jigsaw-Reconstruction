"""Greedy and best-buddy assembly for Type-1 jigsaw puzzles.

The assembly works with matrix indices (0..N-1).  ``CompatMatrices.piece_ids``
maps them back to the dataset's piece ids.

Algorithm
---------
1. Build mutual best-neighbour edges (best-buddy) or each piece's best edge
   (greedy), sorted by compatibility cost.
2. Merge pieces into clusters with relative integer coordinates.  A merge is
   rejected if two pieces collide or the cluster's bounding box exceeds the
   grid.
3. Place the largest cluster, then place remaining clusters at the
   lowest-cost non-overlapping translation.
4. Fill remaining holes greedily with pieces that have the cheapest edge to an
   already placed neighbour.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .compat import CompatMatrices, calibrate_directions


@dataclass
class AssemblyResult:
    assignment: dict[int, tuple[int, int]]  # piece_id -> (row, col)
    status: str = "ok"
    conflicts: int = 0
    n_clusters: int = 0
    cluster_sizes: list[int] = field(default_factory=list)
    method: str = "best_buddy"

    @property
    def n_pieces(self) -> int:
        return len(self.assignment)


def _calibrated(C: CompatMatrices, mode: str | None) -> tuple[np.ndarray, np.ndarray]:
    H = np.asarray(C.H, dtype=np.float64).copy()
    V = np.asarray(C.V, dtype=np.float64).copy()
    if mode:
        H, V = calibrate_directions(H, V, method=mode)
    return H, V


def _buddy_edges(
    H: np.ndarray, V: np.ndarray, *, require_mutual: bool
) -> list[tuple[float, int, int, str]]:
    """Return candidate edges ``(cost, i, j, 'right'|'down')``."""
    n = H.shape[0]
    edges: list[tuple[float, int, int, str]] = []
    best_r = np.argmin(H, axis=1)
    best_l = np.argmin(H, axis=0)
    best_d = np.argmin(V, axis=1)
    best_u = np.argmin(V, axis=0)
    for i in range(n):
        j = int(best_r[i])
        if j != i and (not require_mutual or int(best_l[j]) == i):
            edges.append((float(H[i, j]), i, j, "right"))
        j = int(best_d[i])
        if j != i and (not require_mutual or int(best_u[j]) == i):
            edges.append((float(V[i, j]), i, j, "down"))
    # Deterministic order: cost, direction, then ids.
    dir_rank = {"right": 0, "down": 1}
    edges.sort(key=lambda e: (e[0], dir_rank[e[3]], e[1], e[2]))
    return edges


def _merge_clusters(
    clusters: dict[int, dict[int, tuple[int, int]]],
    cluster_of: dict[int, int],
    ca: int,
    cb: int,
    shift: tuple[int, int],
    rows: int,
    cols: int,
) -> bool:
    A = clusters[ca]
    B = clusters[cb]
    tb = {idx: (r + shift[0], c + shift[1]) for idx, (r, c) in B.items()}
    # Coordinate collision, not piece-id collision: the clusters are disjoint
    # by construction, but their placed cells may overlap after translation.
    if set(A.values()).intersection(tb.values()):
        return False
    all_cells = list(A.values()) + list(tb.values())
    rs = [r for r, _ in all_cells]
    cs = [c for _, c in all_cells]
    if max(rs) - min(rs) + 1 > rows or max(cs) - min(cs) + 1 > cols:
        return False
    A.update(tb)
    for idx in B:
        cluster_of[idx] = ca
    del clusters[cb]
    return True


def _cluster_bbox(cells: Iterable[tuple[int, int]]) -> tuple[int, int, int, int]:
    cells = list(cells)
    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]
    return min(rs), max(rs), min(cs), max(cs)


def _translation_costs(
    cells: dict[int, tuple[int, int]],
    grid: dict[tuple[int, int], int],
    H: np.ndarray,
    V: np.ndarray,
) -> float:
    cost = 0.0
    for idx, (r, c) in cells.items():
        k = grid.get((r, c + 1))
        if k is not None:
            cost += H[idx, k]
        k = grid.get((r, c - 1))
        if k is not None:
            cost += H[k, idx]
        k = grid.get((r + 1, c))
        if k is not None:
            cost += V[idx, k]
        k = grid.get((r - 1, c))
        if k is not None:
            cost += V[k, idx]
    return float(cost)


def _place_clusters(
    clusters: dict[int, dict[int, tuple[int, int]]],
    H: np.ndarray,
    V: np.ndarray,
    rows: int,
    cols: int,
) -> tuple[dict[tuple[int, int], int], list[int]]:
    """Place clusters; returns grid and cluster ids that could not be placed."""
    grid: dict[tuple[int, int], int] = {}
    order = sorted(
        clusters.items(),
        key=lambda kv: (-len(kv[1]), _cluster_bbox(kv[1].values()), kv[0]),
    )
    failed: list[int] = []
    for cid, cells in order:
        rmin, rmax, cmin, cmax = _cluster_bbox(cells.values())
        h = rmax - rmin + 1
        w = cmax - cmin + 1
        if h > rows or w > cols:
            failed.append(cid)
            continue
        best: tuple[float, int, int] | None = None
        for dr in range(0, rows - h + 1):
            for dc in range(0, cols - w + 1):
                trans = {
                    idx: (r - rmin + dr, c - cmin + dc)
                    for idx, (r, c) in cells.items()
                }
                if any(slot in grid for slot in trans.values()):
                    continue
                cost = _translation_costs(trans, grid, H, V)
                # Prefer top-left on ties for determinism.
                key = (cost, dr, dc)
                if best is None or key < best:
                    best = key
        if best is None:
            failed.append(cid)
            continue
        dr, dc = best[1], best[2]
        for idx, (r, c) in cells.items():
            grid[(r - rmin + dr, c - cmin + dc)] = idx
    return grid, failed


def _fill_holes(
    grid: dict[tuple[int, int], int],
    unplaced: set[int],
    H: np.ndarray,
    V: np.ndarray,
    rows: int,
    cols: int,
) -> None:
    """Greedily fill empty cells adjacent to placed pieces."""
    empty = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in grid]
    while unplaced and empty:
        best_choice: tuple[float, tuple[int, int], int] | None = None
        # Prefer slots with placed neighbours; among them the cheapest edge.
        for slot in empty:
            r, c = slot
            neighbours = []
            k = grid.get((r, c - 1))
            if k is not None:  # piece left of slot
                neighbours.append(("Hleft", k))
            k = grid.get((r, c + 1))
            if k is not None:  # piece right of slot
                neighbours.append(("Hright", k))
            k = grid.get((r - 1, c))
            if k is not None:  # piece above slot
                neighbours.append(("Vup", k))
            k = grid.get((r + 1, c))
            if k is not None:  # piece below slot
                neighbours.append(("Vdown", k))
            if not neighbours:
                continue
            for idx in unplaced:
                cost = 0.0
                for kind, k in neighbours:
                    if kind == "Hleft":
                        cost += H[k, idx]
                    elif kind == "Hright":
                        cost += H[idx, k]
                    elif kind == "Vup":
                        cost += V[k, idx]
                    else:
                        cost += V[idx, k]
                key = (cost, slot, idx)
                if best_choice is None or key < best_choice:
                    best_choice = key
        if best_choice is None:
            # Disconnected remainder: seed the first empty cell with the piece
            # that has the strongest best-buddy link to another unplaced piece.
            slot = min(empty)
            idx = min(unplaced)
            grid[slot] = idx
            unplaced.remove(idx)
            empty.remove(slot)
            continue
        cost, slot, idx = best_choice
        grid[slot] = idx
        unplaced.remove(idx)
        empty.remove(slot)


def _grid_cost(grid: dict[tuple[int, int], int], H: np.ndarray, V: np.ndarray, rows: int, cols: int) -> float:
    cost = 0.0
    for r in range(rows):
        for c in range(cols):
            i = grid[(r, c)]
            if c + 1 < cols:
                cost += H[i, grid[(r, c + 1)]]
            if r + 1 < rows:
                cost += V[i, grid[(r + 1, c)]]
    return float(cost)


def assemble_pointer(
    C: CompatMatrices,
    rows: int,
    cols: int,
    *,
    calibrate: str | None = "median",
) -> AssemblyResult | None:
    """Grid-constrained best-pointer propagation.

    For every possible seed, fill the grid row-major.  A cell (r,c) is
    constrained by its left neighbour (best right pointer) and its upper
    neighbour (best down pointer); both must agree when both exist.  The
    lowest-cost complete grid over all seeds is returned.

    This avoids the main failure of unconstrained cluster merging: a false
    mutual-best edge between two border pieces would push a cluster outside
    the grid, but here every placement is constrained to an in-bounds cell.
    """
    H, V = _calibrated(C, calibrate)
    n = C.n
    if rows * cols != n:
        raise ValueError(f"grid {rows}x{cols} != {n} pieces")

    best_right = np.argmin(H, axis=1)
    best_down = np.argmin(V, axis=1)
    best: tuple[float, dict[tuple[int, int], int]] | None = None

    for seed in range(n):
        grid: dict[tuple[int, int], int] = {(0, 0): seed}
        used: dict[int, tuple[int, int]] = {seed: (0, 0)}
        ok = True
        for r in range(rows):
            for c in range(cols):
                if (r, c) in grid:
                    continue
                cand: list[tuple[float, int]] = []
                if c > 0:
                    left = grid[(r, c - 1)]
                    j = int(best_right[left])
                    cand.append((float(H[left, j]), j))
                if r > 0:
                    above = grid[(r - 1, c)]
                    j = int(best_down[above])
                    cand.append((float(V[above, j]), j))
                if not cand:
                    ok = False
                    break
                if len(cand) == 2 and cand[0][1] != cand[1][1]:
                    # Two independent best-pointer constraints disagree.
                    ok = False
                    break
                _, j = cand[0]
                if j in used:
                    ok = False
                    break
                grid[(r, c)] = j
                used[j] = (r, c)
            if not ok:
                break
        if not ok or len(grid) != n:
            continue
        cost = _grid_cost(grid, H, V, rows, cols)
        if best is None or cost < best[0]:
            best = (cost, grid)

    if best is None:
        return None
    grid = best[1]
    assignment = {C.piece_ids[idx]: slot for slot, idx in grid.items()}
    return AssemblyResult(
        assignment=assignment,
        status="ok",
        conflicts=0,
        n_clusters=1,
        cluster_sizes=[n],
        method="best_pointer",
    )


def assemble_beam(
    C: CompatMatrices,
    rows: int,
    cols: int,
    *,
    top_k: int = 5,
    beam_width: int = 500,
    violation_weight: float = 1.0,
    calibrate: str | None = "median",
) -> AssemblyResult | None:
    """Beam search over row-major grid fillings.

    Candidates for a cell come from the top-k best right pointers of its left
    neighbour and the top-k best down pointers of its upper neighbour.  States
    are ranked by ``cost + violation_weight * violations`` where a violation
    means the placed piece is not the best pointer from that neighbour.  The
    true grid has few violations even when a few top-1 pointers are wrong,
    while a fully false grid accumulates many violations.
    """
    H, V = _calibrated(C, calibrate)
    n = C.n
    if rows * cols != n:
        raise ValueError(f"grid {rows}x{cols} != {n} pieces")

    order_r = np.argsort(H, axis=1, kind="stable")
    order_d = np.argsort(V, axis=1, kind="stable")
    best_r = order_r[:, 0]
    best_d = order_d[:, 0]
    cells = [(r, c) for r in range(rows) for c in range(cols)]

    # State: grid dict, used frozenset, cost, violations.
    states: list[tuple[float, int, float, dict[tuple[int, int], int], frozenset[int]]] = []
    for seed in range(n):
        grid = {cells[0]: int(seed)}
        states.append((0.0, 0, 0.0, grid, frozenset([int(seed)])))

    for r, c in cells[1:]:
        new_states = []
        left_slot = (r, c - 1) if c > 0 else None
        up_slot = (r - 1, c) if r > 0 else None
        for _, viol, cost, grid, used in states:
            cand: dict[int, float] = {}
            if left_slot is not None:
                left = grid[left_slot]
                for j in order_r[left, :top_k]:
                    j = int(j)
                    if j not in used:
                        cand[j] = cand.get(j, 0.0) + float(H[left, j])
            if up_slot is not None:
                up = grid[up_slot]
                for j in order_d[up, :top_k]:
                    j = int(j)
                    if j not in used:
                        cand[j] = cand.get(j, 0.0) + float(V[up, j])
            for j, edge_cost in cand.items():
                v = 0
                if left_slot is not None and int(best_r[grid[left_slot]]) != j:
                    v += 1
                if up_slot is not None and int(best_d[grid[up_slot]]) != j:
                    v += 1
                g2 = dict(grid)
                g2[(r, c)] = j
                new_states.append(
                    (cost + edge_cost + violation_weight * v, viol + v, cost + edge_cost, g2, used | {j})
                )
        if not new_states:
            return None
        new_states.sort(key=lambda s: (s[0], s[1], s[2]))
        states = new_states[:beam_width]

    if not states:
        return None
    # Final ranking prioritises fewer violations, then lower cost.
    states.sort(key=lambda s: (s[1], s[2]))
    _, viol, cost, grid, _ = states[0]
    assignment = {C.piece_ids[idx]: slot for slot, idx in grid.items()}
    return AssemblyResult(
        assignment=assignment,
        status="ok" if viol == 0 else f"beam_viol={viol}",
        conflicts=viol,
        n_clusters=1,
        cluster_sizes=[n],
        method="beam",
    )


def pointer_violations(
    C: CompatMatrices,
    assignment: dict[int, tuple[int, int]],
    rows: int,
    cols: int,
    *,
    calibrate: str | None = "median",
) -> int:
    """Number of cells whose piece is not the best pointer from left/above."""
    H, V = _calibrated(C, calibrate)
    best_r = np.argmin(H, axis=1)
    best_d = np.argmin(V, axis=1)
    idx = {pid: i for i, pid in enumerate(C.piece_ids)}
    grid = {slot: idx[pid] for pid, slot in assignment.items()}
    v = 0
    for r in range(rows):
        for c in range(cols):
            i = grid[(r, c)]
            if c > 0 and int(best_r[grid[(r, c - 1)]]) != i:
                v += 1
            if r > 0 and int(best_d[grid[(r - 1, c)]]) != i:
                v += 1
    return v


def solve_portfolio(
    C: CompatMatrices,
    rows: int,
    cols: int,
    *,
    calibrate: str | None = "median",
    top_k: int = 5,
    beam_width: int = 500,
    cyclic_repair: bool = False,
) -> AssemblyResult:
    """Pointer first; otherwise pick the candidate with fewest pointer violations.

    The strict pointer assembly has perfect precision when it returns a grid.
    When it fails, best-buddy and beam search are compared by the number of
    violated best-pointer constraints (an unsupervised criterion), with MGC
    cost as a deterministic tie-break.
    """
    ptr = assemble_pointer(C, rows, cols, calibrate=calibrate)
    if ptr is not None:
        ptr.method = "portfolio_pointer"
        return ptr

    bb = assemble(C, rows, cols, require_mutual=True, calibrate=calibrate)
    bb_v = pointer_violations(C, bb.assignment, rows, cols, calibrate=calibrate)
    candidates = [(bb_v, bb)]

    beam = assemble_beam(
        C, rows, cols, top_k=top_k, beam_width=beam_width, calibrate=calibrate
    )
    if beam is not None:
        beam_v = pointer_violations(C, beam.assignment, rows, cols, calibrate=calibrate)
        candidates.append((beam_v, beam))

    # Fewest violations wins; the tuple's second element keeps deterministic
    # order (BB before beam on ties).
    candidates.sort(key=lambda t: (t[0], 0 if t[1].method == "best_buddy" else 1))
    best_v, best = candidates[0]
    if cyclic_repair:
        from .improve import cyclic_shift_search

        cyc = cyclic_shift_search(best.assignment, C, rows, cols, calibrate=calibrate)
        best.assignment = cyc.assignment
        best_v = pointer_violations(C, best.assignment, rows, cols, calibrate=calibrate)
    best.status = f"fallback_viol={best_v}"
    best.method = "portfolio_" + best.method
    best.conflicts = best_v
    return best


def assemble(
    C: CompatMatrices,
    rows: int,
    cols: int,
    *,
    require_mutual: bool = True,
    calibrate: str | None = "median",
) -> AssemblyResult:
    """Assemble a puzzle.  Returns a bijection or a deterministic fallback."""
    H, V = _calibrated(C, calibrate)
    n = C.n
    if rows * cols != n:
        raise ValueError(f"grid {rows}x{cols} != {n} pieces")

    edges = _buddy_edges(H, V, require_mutual=require_mutual)

    clusters: dict[int, dict[int, tuple[int, int]]] = {
        i: {i: (0, 0)} for i in range(n)
    }
    cluster_of = {i: i for i in range(n)}
    conflicts = 0
    for _, i, j, direction in edges:
        ca, cb = cluster_of[i], cluster_of[j]
        if ca == cb:
            ri, ci = clusters[ca][i]
            rj, cj = clusters[ca][j]
            dr, dc = (0, 1) if direction == "right" else (1, 0)
            if (rj, cj) != (ri + dr, ci + dc):
                conflicts += 1
            continue
        ri, ci = clusters[ca][i]
        rj, cj = clusters[cb][j]
        if direction == "right":
            shift = (ri - rj, ci + 1 - cj)
        else:
            shift = (ri + 1 - rj, ci - cj)
        if not _merge_clusters(clusters, cluster_of, ca, cb, shift, rows, cols):
            conflicts += 1

    cluster_sizes = sorted((len(v) for v in clusters.values()), reverse=True)
    n_clusters = len(clusters)
    grid, failed = _place_clusters(clusters, H, V, rows, cols)
    unplaced = set(range(n)) - set(grid.values())
    # Failed clusters become individual pieces; _fill_holes places them.
    _fill_holes(grid, unplaced, H, V, rows, cols)

    status = "ok"
    if len(grid) != n or len(set(grid.values())) != n:
        status = "fallback"
        # Guarantee a valid bijection: deterministic row-major fill.
        used = set(grid.values())
        slots = [(r, c) for r in range(rows) for c in range(cols)]
        free = [s for s in slots if s not in grid]
        rest = [i for i in range(n) if i not in used]
        for slot, idx in zip(free, rest):
            grid[slot] = idx
        conflicts += 1

    assignment = {
        C.piece_ids[idx]: slot for slot, idx in grid.items()
    }
    return AssemblyResult(
        assignment=assignment,
        status=status,
        conflicts=conflicts,
        n_clusters=n_clusters,
        cluster_sizes=cluster_sizes,
        method="best_buddy" if require_mutual else "greedy",
    )
