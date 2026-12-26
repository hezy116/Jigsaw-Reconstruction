"""Pairwise compatibility matrices for Type-1 jigsaw puzzles.

Conventions
-----------
``C_H[i, j]`` is the cost of placing piece ``j`` immediately to the **right**
of piece ``i``.  ``C_V[i, j]`` is the cost of placing ``j`` immediately
**below** ``i``.  The matrices are not symmetric: ``C_H[i, j]`` and
``C_H[j, i]`` describe different physical seams.

Only ``C_H`` and ``C_V`` are built.  A join with ``j`` to the left of ``i``
uses ``C_H[j, i]``; a join with ``j`` above ``i`` uses ``C_V[j, i]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np


@dataclass
class CompatMatrices:
    H: np.ndarray  # (N, N) i left, j right
    V: np.ndarray  # (N, N) i above, j below
    piece_ids: list[int]
    method: str = "mgc"

    @property
    def n(self) -> int:
        return len(self.piece_ids)

    def right(self, i: int, j: int) -> float:
        return float(self.H[i, j])

    def down(self, i: int, j: int) -> float:
        return float(self.V[i, j])

    def left(self, i: int, j: int) -> float:
        """Cost of j immediately left of i."""
        return float(self.H[j, i])

    def up(self, i: int, j: int) -> float:
        """Cost of j immediately above i."""
        return float(self.V[j, i])


def preprocess(images: np.ndarray, blur_sigma: float = 0.0) -> np.ndarray:
    """uint8 RGB (N,H,W,3) -> float32 [0,1], optional Gaussian blur."""
    x = images.astype(np.float32) / 255.0
    if blur_sigma and blur_sigma > 0:
        x = np.stack(
            [cv2.GaussianBlur(im, (0, 0), sigmaX=blur_sigma) for im in x],
            axis=0,
        )
    return x


# ---------------------------------------------------------------------------
# Simple pixel metrics
# ---------------------------------------------------------------------------


def _resolve_ids(n: int, piece_ids: Sequence[int] | None) -> list[int]:
    if piece_ids is None:
        return list(range(n))
    ids = list(piece_ids)
    if len(ids) != n:
        raise ValueError(f"piece_ids has {len(ids)} entries, expected {n}")
    return ids


def _l1_or_ssd(
    images: np.ndarray,
    *,
    kind: str = "l1",
    width: int = 1,
    piece_ids: Sequence[int] | None = None,
) -> CompatMatrices:
    """Boundary pixel difference. ``images`` is float32 (N,H,W,3)."""
    if kind not in {"l1", "ssd"}:
        raise ValueError(kind)
    n, h, w = images.shape[:3]
    width = max(1, min(width, w, h))
    # Horizontal: a's right columns vs b's left columns.
    a_right = images[:, :, -width:, :]  # (N, H, k, 3)
    b_left = images[:, :, :width, :]  # (N, H, k, 3)
    # For a left / b right, compare a's rightmost k columns with b's
    # leftmost k columns in reverse order so adjacent columns line up.
    a_h = a_right[:, :, ::-1, :]  # (N,H,k,3): k=1 -> rightmost
    diff_h = b_left[:, None, :, :, :] - a_h[None, :, :, :, :]
    # diff_h: (a,b,H,k,3)
    if kind == "l1":
        C_H = np.abs(diff_h).mean(axis=(2, 3, 4))
    else:
        C_H = (diff_h * diff_h).mean(axis=(2, 3, 4))

    a_bottom = images[:, -width:, :, :]  # (N,k,W,3)
    b_top = images[:, :width, :, :]  # (N,k,W,3)
    a_v = a_bottom[:, ::-1, :, :]
    diff_v = b_top[:, None, :, :, :] - a_v[None, :, :, :, :]
    if kind == "l1":
        C_V = np.abs(diff_v).mean(axis=(2, 3, 4))
    else:
        C_V = (diff_v * diff_v).mean(axis=(2, 3, 4))

    np.fill_diagonal(C_H, np.inf)
    np.fill_diagonal(C_V, np.inf)
    return CompatMatrices(
        H=C_H, V=C_V, piece_ids=_resolve_ids(n, piece_ids), method=kind
    )


def l1_matrices(
    images: np.ndarray, width: int = 1, piece_ids: Sequence[int] | None = None
) -> CompatMatrices:
    return _l1_or_ssd(images, kind="l1", width=width, piece_ids=piece_ids)


def ssd_matrices(
    images: np.ndarray, width: int = 1, piece_ids: Sequence[int] | None = None
) -> CompatMatrices:
    return _l1_or_ssd(images, kind="ssd", width=width, piece_ids=piece_ids)


# ---------------------------------------------------------------------------
# MGC
# ---------------------------------------------------------------------------


def _edge_gradient_samples(
    images: np.ndarray, side: str, width: int
) -> np.ndarray:
    """Return gradient samples for one side.

    All gradients point in the same reading direction (right for horizontal
    sides, down for vertical sides), so cross-seam gradients can be compared
    directly.

    Returns shape ``(N, S, 3)`` where S is the number of gradient samples.
    """
    n, h, w = images.shape[:3]
    extent = w if side in {"left", "right"} else h
    width = max(1, min(width, extent - 1))
    if side == "right":
        # images[:, :, w-1-t] - images[:, :, w-2-t], t=0..width-1
        layers = [
            images[:, :, w - 1 - t, :] - images[:, :, w - 2 - t, :]
            for t in range(width)
        ]
    elif side == "left":
        layers = [
            images[:, :, 1 + t, :] - images[:, :, t, :]
            for t in range(width)
        ]
    elif side == "bottom":
        layers = [
            images[:, h - 1 - t, :, :] - images[:, h - 2 - t, :, :]
            for t in range(width)
        ]
    elif side == "top":
        layers = [
            images[:, 1 + t, :, :] - images[:, t, :, :]
            for t in range(width)
        ]
    else:
        raise ValueError(side)
    # (N, width, P, 3) -> (N, width*P, 3)
    return np.stack(layers, axis=1).reshape(n, -1, 3)


def _gradient_stats(samples: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-piece mean and inverse covariance of gradient samples.

    Adds a tiny set of dummy directions to avoid singular covariance on flat
    boundaries, then a relative ridge.
    """
    n = samples.shape[0]
    mus = samples.mean(axis=1)
    invs = np.empty((n, 3, 3), dtype=np.float64)
    dummy = 1e-3 * np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [-1.0, -1.0, -1.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    for i in range(n):
        s = samples[i].astype(np.float64)
        s = np.concatenate([s, dummy], axis=0)
        cov = np.cov(s, rowvar=False, bias=True)
        if cov.ndim == 0:
            cov = np.eye(3) * float(cov)
        # Relative ridge: scale by average variance so it works for dark/flat
        # pieces as well as high-contrast ones.
        scale = float(np.trace(cov) / 3.0)
        cov = cov + eps * (scale + 1e-8) * np.eye(3)
        invs[i] = np.linalg.inv(cov)
    return mus, invs


def _mahalanobis_pairs(
    cross: np.ndarray, mus: np.ndarray, invs: np.ndarray, *, mode: str
) -> np.ndarray:
    """Mean Mahalanobis distance for all ordered pairs.

    ``cross`` shape (N,N,L,3).  For ``mode='left'`` the mean/cov belong to the
    first (left/top) piece and ``cross`` is used directly.  For
    ``mode='right'`` they belong to the second (right/bottom) piece; since
    ``_edge_gradient_samples`` already orients all gradients in the positive
    reading direction (+x / +y), ``cross`` is used directly here as well.
    """
    if mode == "left":
        diff = cross - mus[:, None, None, :]
        # diff: (i,j,l,a); inv: (i,a,b) -> quadratic form per pixel
        quad = np.einsum("ijla,iab,ijlb->ijl", diff, invs, diff)
    elif mode == "right":
        diff = cross - mus[None, :, None, :]
        # covariance indexed by the right/bottom piece j
        quad = np.einsum("ijla,jab,ijlb->ijl", diff, invs, diff)
    else:
        raise ValueError(mode)
    return quad.mean(axis=2)


def mgc_matrices(
    images: np.ndarray,
    *,
    width: int = 1,
    eps: float = 1e-4,
    blur_sigma: float = 0.0,
    piece_ids: Sequence[int] | None = None,
) -> CompatMatrices:
    """Mahalanobis Gradient Compatibility matrices.

    ``C_H[a,b]`` is the MGC cost of a's right edge against b's left edge.
    ``C_V[a,b]`` is the cost of a's bottom edge against b's top edge.
    Costs are means over boundary pixels, so horizontal and vertical costs
    are on the same per-pixel scale even for rectangular pieces.
    """
    x = preprocess(images, blur_sigma=blur_sigma)
    n, h, w = x.shape[:3]
    width = max(1, min(width, w, h))

    # Horizontal
    g_right = _edge_gradient_samples(x, "right", width)  # (N,S,3)
    g_left = _edge_gradient_samples(x, "left", width)
    mu_r, inv_r = _gradient_stats(g_right, eps)
    mu_l, inv_l = _gradient_stats(g_left, eps)
    right_pix = x[:, :, -1, :]  # (N,H,3)
    left_pix = x[:, :, 0, :]
    cross_h = left_pix[None, :, :, :] - right_pix[:, None, :, :]  # (a,b,H,3)
    D_lr = _mahalanobis_pairs(cross_h, mu_r, inv_r, mode="left")
    D_rl = _mahalanobis_pairs(cross_h, mu_l, inv_l, mode="right")
    C_H = D_lr + D_rl

    # Vertical
    g_bottom = _edge_gradient_samples(x, "bottom", width)
    g_top = _edge_gradient_samples(x, "top", width)
    mu_b, inv_b = _gradient_stats(g_bottom, eps)
    mu_t, inv_t = _gradient_stats(g_top, eps)
    bottom_pix = x[:, -1, :, :]  # (N,W,3)
    top_pix = x[:, 0, :, :]
    cross_v = top_pix[None, :, :, :] - bottom_pix[:, None, :, :]
    D_tb = _mahalanobis_pairs(cross_v, mu_b, inv_b, mode="left")
    D_bt = _mahalanobis_pairs(cross_v, mu_t, inv_t, mode="right")
    C_V = D_tb + D_bt

    np.fill_diagonal(C_H, np.inf)
    np.fill_diagonal(C_V, np.inf)
    return CompatMatrices(
        H=C_H, V=C_V, piece_ids=_resolve_ids(n, piece_ids), method="mgc"
    )


# ---------------------------------------------------------------------------
# Calibration / diagnostics
# ---------------------------------------------------------------------------


def calibrate_directions(
    C_H: np.ndarray, C_V: np.ndarray, method: str = "median"
) -> tuple[np.ndarray, np.ndarray]:
    """Put horizontal and vertical costs on a comparable scale.

    ``median`` divides by the median finite off-diagonal cost; ``zscore``
    standardizes using the mean/std.  Neither changes per-row rankings.
    """
    H = np.asarray(C_H, dtype=np.float64)
    V = np.asarray(C_V, dtype=np.float64)
    if method == "median":
        h_scale = np.median(H[~np.eye(H.shape[0], dtype=bool)]) if H.size else 1.0
        v_scale = np.median(V[~np.eye(V.shape[0], dtype=bool)]) if V.size else 1.0
        h_scale = h_scale if h_scale > 0 else 1.0
        v_scale = v_scale if v_scale > 0 else 1.0
        return H / h_scale, V / v_scale
    if method == "zscore":
        def _z(a: np.ndarray) -> np.ndarray:
            vals = a[~np.eye(a.shape[0], dtype=bool)]
            mu = float(vals.mean()) if vals.size else 0.0
            sd = float(vals.std()) if vals.size else 1.0
            return (a - mu) / (sd if sd > 0 else 1.0)

        return _z(H), _z(V)
    raise ValueError(method)


def top1_stats(C: np.ndarray, true_pairs: Sequence[tuple[int, int]], eps: float = 1e-9) -> dict:
    """Diagnostics for one direction: top-1 accuracy, MRR, tie rate.

    ``true_pairs`` are (i, j) with j the correct neighbour in that direction.
    """
    n = C.shape[0]
    order = np.argsort(C, axis=1, kind="stable")
    top1 = 0
    mrr = 0.0
    ties = 0
    for i, j in true_pairs:
        row_order = order[i]
        rank = int(np.where(row_order == j)[0][0])
        top1 += int(rank == 0)
        mrr += 1.0 / (rank + 1)
        if n > 1:
            gap = float(C[i, row_order[1]] - C[i, row_order[0]])
            if abs(gap) <= eps:
                ties += 1
    denom = max(1, len(true_pairs))
    return {
        "top1": top1 / denom,
        "mrr": mrr / denom,
        "tie_rate": ties / denom,
        "n": len(true_pairs),
    }
