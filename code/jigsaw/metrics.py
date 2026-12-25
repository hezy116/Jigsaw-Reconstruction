"""Pure metric functions. No file I/O, no ground-truth loading."""

from __future__ import annotations

from typing import Mapping

Slot = tuple[int, int]


def placement_accuracy(pred: Mapping[int, Slot], gt: Mapping[int, Slot]) -> float:
    """Fraction of pieces whose absolute (row, col) is correct."""
    if not gt:
        raise ValueError("empty ground truth")
    correct = sum(1 for pid, slot in gt.items() if pred.get(pid) == slot)
    return correct / len(gt)


def neighbor_accuracy(
    pred: Mapping[int, Slot],
    gt: Mapping[int, Slot],
    rows: int,
    cols: int,
) -> tuple[float, float]:
    """Horizontal and vertical neighbour accuracy.

    A true adjacent pair (a, b) counts if the prediction puts b at
    ``pred[a] + (0, 1)`` (horizontal) or ``pred[a] + (1, 0)`` (vertical).
    Relative adjacency is what is measured, not absolute placement.
    Denumerators are ``rows*(cols-1)`` and ``(rows-1)*cols``.
    """
    gt_inv: dict[Slot, int] = {slot: pid for pid, slot in gt.items()}
    h_ok = h_tot = v_ok = v_tot = 0
    for r in range(rows):
        for c in range(cols):
            a = gt_inv.get((r, c))
            if a is None:
                continue
            if c + 1 < cols:
                b = gt_inv.get((r, c + 1))
                h_tot += 1
                if b is not None:
                    pa, pb = pred.get(a), pred.get(b)
                    if pa is not None and pb == (pa[0], pa[1] + 1):
                        h_ok += 1
            if r + 1 < rows:
                b = gt_inv.get((r + 1, c))
                v_tot += 1
                if b is not None:
                    pa, pb = pred.get(a), pred.get(b)
                    if pa is not None and pb == (pa[0] + 1, pa[1]):
                        v_ok += 1
    h = h_ok / h_tot if h_tot else 0.0
    v = v_ok / v_tot if v_tot else 0.0
    return h, v


def exact_solve(pred: Mapping[int, Slot], gt: Mapping[int, Slot]) -> bool:
    """True iff every piece is in its correct absolute cell."""
    return len(pred) == len(gt) and all(pred.get(pid) == slot for pid, slot in gt.items())


def evaluate_prediction(
    pred: Mapping[int, Slot],
    gt: Mapping[int, Slot],
    rows: int,
    cols: int,
) -> dict:
    h, v = neighbor_accuracy(pred, gt, rows, cols)
    return {
        "placement_acc": placement_accuracy(pred, gt),
        "neighbor_h_acc": h,
        "neighbor_v_acc": v,
        "exact_solve": int(exact_solve(pred, gt)),
        "n_pieces": len(gt),
    }


def is_bijection(assignment: Mapping[int, Slot], rows: int, cols: int) -> bool:
    """Every piece mapped to a distinct in-bounds cell."""
    if len(assignment) != rows * cols:
        return False
    slots = set(assignment.values())
    if len(slots) != len(assignment):
        return False
    return all(0 <= r < rows and 0 <= c < cols for r, c in slots)
