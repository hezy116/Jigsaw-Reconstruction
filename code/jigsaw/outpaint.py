"""Outpaint-then-Match: O(N) per-piece border extension for gapped jigsaw puzzles.

Extends each piece outward by ``pad`` pixels on all four sides before computing
compatibility, turning a physical gap of ``2 * pad`` pixels into a virtual
contact seam in O(N) instead of O(N^2).
"""

from __future__ import annotations

import cv2
import numpy as np


def _linear_extrap_ring(tile: np.ndarray, pad: int) -> np.ndarray:
    """Linearly project inner border strip outward by ``pad`` pixels."""
    h, w = tile.shape[:2]
    k = max(2, min(6, h // 2, w // 2))
    out = np.zeros((h + 2 * pad, w + 2 * pad, 3), dtype=np.float32)
    f = tile.astype(np.float32)
    out[pad : pad + h, pad : pad + w] = f

    # Compute per-pixel directional slopes at each of the 4 borders
    t = np.arange(k, dtype=np.float32)
    dt = t - t.mean()
    w_slope = dt / (np.sum(dt * dt) + 1e-6)

    # Top: rows 0..k-1 (outward is negative t)
    top_strip = f[:k, :, :]
    top_mean = top_strip.mean(axis=0)
    top_slope = np.tensordot(w_slope, top_strip, axes=(0, 0))
    for d in range(1, pad + 1):
        out[pad - d, pad : pad + w] = np.clip(top_mean + top_slope * (-d - t.mean()) * 0.6, 0, 255)

    # Bottom: rows h-k..h-1 (outward is positive)
    bot_strip = f[h - k :, :, :]
    bot_mean = bot_strip.mean(axis=0)
    bot_slope = np.tensordot(w_slope, bot_strip, axes=(0, 0))
    for d in range(1, pad + 1):
        out[pad + h - 1 + d, pad : pad + w] = np.clip(bot_mean + bot_slope * ((k - 1 + d) - t.mean()) * 0.6, 0, 255)

    # Left & Right (including corners using already-filled top/bottom rows)
    left_strip = out[:, pad : pad + k, :]
    left_mean = left_strip.mean(axis=1)
    left_slope = np.tensordot(left_strip, w_slope, axes=(1, 0))
    for d in range(1, pad + 1):
        out[:, pad - d] = np.clip(left_mean + left_slope * (-d - t.mean()) * 0.6, 0, 255)

    right_strip = out[:, pad + w - k : pad + w, :]
    right_mean = right_strip.mean(axis=1)
    right_slope = np.tensordot(right_strip, w_slope, axes=(1, 0))
    for d in range(1, pad + 1):
        out[:, pad + w - 1 + d] = np.clip(right_mean + right_slope * ((k - 1 + d) - t.mean()) * 0.6, 0, 255)

    return np.clip(out, 0, 255).astype(np.uint8)


def outpaint_piece(tile: np.ndarray, pad: int, mode: str = "hybrid") -> np.ndarray:
    """Extend a single RGB uint8 piece outward by ``pad`` pixels on all sides."""
    if pad <= 0:
        return tile.copy()
    h, w = tile.shape[:2]
    extrap = _linear_extrap_ring(tile, pad)
    if mode == "extrap":
        return extrap

    # OpenCV Telea structure-preserving inpainting on the outer pad ring
    canvas = np.zeros((h + 2 * pad, w + 2 * pad, 3), dtype=np.uint8)
    canvas[pad : pad + h, pad : pad + w] = tile
    mask = np.full((h + 2 * pad, w + 2 * pad), 255, dtype=np.uint8)
    mask[pad : pad + h, pad : pad + w] = 0
    telea = cv2.inpaint(canvas, mask, inpaintRadius=max(3, pad), flags=cv2.INPAINT_TELEA)
    if mode == "telea":
        return telea

    # Hybrid blend on outer ring, exact original pixels in the center
    blended = np.clip(0.5 * extrap.astype(np.float32) + 0.5 * telea.astype(np.float32), 0, 255).astype(np.uint8)
    blended[pad : pad + h, pad : pad + w] = tile
    return blended


def outpaint_puzzle_images(images: np.ndarray, pad: int, mode: str = "hybrid") -> np.ndarray:
    """Outpaint all N pieces of a puzzle in O(N)."""
    if pad <= 0:
        return images.copy()
    return np.stack([outpaint_piece(im, pad=pad, mode=mode) for im in images], axis=0)
