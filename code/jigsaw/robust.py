"""Robust preprocessing and test-time augmentation for jigsaw stress tests."""

from __future__ import annotations

import cv2
import numpy as np

from .compat import CompatMatrices, mgc_matrices


def preprocess_images(images: np.ndarray, mode: str) -> np.ndarray:
    """Apply a lightweight image-space transform to all pieces (RGB uint8)."""
    if mode == "raw":
        return images.copy()
    if mode == "blur":
        return np.stack([cv2.GaussianBlur(im, (0, 0), sigmaX=0.8) for im in images], axis=0)
    if mode == "bilateral":
        return np.stack(
            [cv2.bilateralFilter(im, d=5, sigmaColor=35, sigmaSpace=35) for im in images], axis=0
        )
    if mode == "clahe":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        out = []
        for im in images:
            lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            out.append(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
        return np.stack(out, axis=0)
    if mode == "unsharp":
        out = []
        for im in images:
            blur = cv2.GaussianBlur(im, (0, 0), sigmaX=1.0)
            out.append(cv2.addWeighted(im, 1.5, blur, -0.5, 0))
        return np.stack(out, axis=0)
    if mode == "gray3":
        out = []
        for im in images:
            g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
            out.append(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB))
        return np.stack(out, axis=0)
    raise ValueError(f"unknown preprocessing mode {mode!r}")


def _rank_normalize(M: np.ndarray) -> np.ndarray:
    out = np.full_like(M, np.inf, dtype=np.float64)
    finite = np.isfinite(M)
    vals = M[finite]
    if vals.size == 0:
        return out
    order = np.argsort(np.argsort(vals, kind="stable"), kind="stable")
    out[finite] = order / max(1, vals.size - 1)
    return out


def tta_mgc_matrices(
    images: np.ndarray,
    piece_ids: list[int],
    views: tuple[str, ...] = ("raw", "blur", "clahe", "gray3"),
) -> CompatMatrices:
    """Rank-average MGC matrices across preprocessing views (test-time augmentation)."""
    hs, vs = [], []
    for view in views:
        im = preprocess_images(images, view)
        C = mgc_matrices(im, piece_ids=piece_ids)
        hs.append(_rank_normalize(C.H))
        vs.append(_rank_normalize(C.V))
    H = np.mean(hs, axis=0)
    V = np.mean(vs, axis=0)
    np.fill_diagonal(H, np.inf)
    np.fill_diagonal(V, np.inf)
    return CompatMatrices(H=H, V=V, piece_ids=list(piece_ids), method="mgc_tta_" + "+".join(views))
