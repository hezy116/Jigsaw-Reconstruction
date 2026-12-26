"""Visual Foundation Model (DINOv2) semantic seam features & unary position prior.

Uses ``facebook/dinov2-small`` (via ``HF_ENDPOINT=https://hf-mirror.com`` when not
already set) to extract dense 8x8 spatial patch tokens + CLS tokens per piece,
enabling:
  1. Cross-gap semantic seam compatibility (15 vectorized features per pair)
  2. Ridge + LogisticRegression unary absolute position & outer-border prior U(i, r, c)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from .features_v2 import EPS, sinkhorn_affinity

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _l2_norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    nrm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(nrm, 1e-8)


class DinoV2Extractor:
    """Lazy-loading CPU/GPU DINOv2 dense patch & CLS token extractor with disk cache."""

    def __init__(
        self,
        model_name: str = "facebook/dinov2-small",
        img_size: int = 112,
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.img_size = int(img_size)
        self.batch_size = int(batch_size)
        self.device = device
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        import torch
        from transformers import AutoModel

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        local_only = Path(self.model_name).exists()
        self._model = AutoModel.from_pretrained(self.model_name, local_files_only=local_only).to(self.device).eval()

    def extract(
        self,
        images_u8: np.ndarray,
        cache_path: str | Path | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (cls_tokens (N, 384), patch_grid (N, G, G, 384)), both L2-normalized."""
        if cache_path is not None:
            cp = Path(cache_path)
            if cp.exists():
                data = np.load(cp)
                return data["cls_tokens"], data["patch_grid"]

        self._ensure_loaded()
        import torch

        n = images_u8.shape[0]
        g = self.img_size // 14
        resized = np.empty((n, self.img_size, self.img_size, 3), dtype=np.float32)
        for i in range(n):
            im = cv2.resize(images_u8[i], (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            resized[i] = (im.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        # (N, 3, H, W)
        tensor = torch.from_numpy(np.transpose(resized, (0, 3, 1, 2)))

        cls_list, grid_list = [], []
        with torch.no_grad():
            for s in range(0, n, self.batch_size):
                batch = tensor[s : s + self.batch_size].to(self.device)
                out = self._model(pixel_values=batch)
                hs = out.last_hidden_state.cpu().numpy()  # (B, 1 + G*G, 384)
                cls_b = _l2_norm(hs[:, 0, :], axis=-1).astype(np.float32)
                pat_b = _l2_norm(hs[:, 1:, :], axis=-1).reshape(-1, g, g, hs.shape[-1]).astype(np.float32)
                cls_list.append(cls_b)
                grid_list.append(pat_b)

        cls_tokens = np.concatenate(cls_list, axis=0)
        patch_grid = np.concatenate(grid_list, axis=0)

        if cache_path is not None:
            cp = Path(cache_path)
            cp.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cp, cls_tokens=cls_tokens, patch_grid=patch_grid)
        return cls_tokens, patch_grid


def _dino_direction_feats(
    strip_A: np.ndarray,
    strip_A_in: np.ndarray,
    strip_B: np.ndarray,
    strip_B_in: np.ndarray,
    cls_tokens: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Compute (N, N, F) semantic seam features for one direction.

    strip_A / strip_A_in: (N, G, D) outermost and 2nd-outermost token strip of piece i.
    strip_B / strip_B_in: (N, G, D) outermost and 2nd-outermost token strip of piece j.
    """
    n, g, _ = strip_A.shape
    # Aligned token-by-token cosine: (N, N, G)
    cos_aln = np.einsum("igd,jgd->ijg", strip_A, strip_B)
    cos_mean = cos_aln.mean(axis=2)
    cos_min = cos_aln.min(axis=2)
    cos_max = cos_aln.max(axis=2)

    # Extrapolated border tokens in latent space
    ext_A = _l2_norm(2.0 * strip_A - strip_A_in, axis=-1)
    ext_B = _l2_norm(2.0 * strip_B - strip_B_in, axis=-1)
    cos_ext = np.einsum("igd,jgd->ijg", ext_A, ext_B).mean(axis=2)

    # Shift-tolerant max cosine over d in {-1, 0, +1}
    cos_shifts = [cos_mean]
    if g > 1:
        cos_shifts.append(np.einsum("igd,jgd->ijg", strip_A[:, :-1, :], strip_B[:, 1:, :]).mean(axis=2))
        cos_shifts.append(np.einsum("igd,jgd->ijg", strip_A[:, 1:, :], strip_B[:, :-1, :]).mean(axis=2))
    cos_shift_max = np.maximum.reduce(cos_shifts)

    # Latent-space MGC analog: cross-seam L2 step minus internal L2 step
    step_A = np.linalg.norm(strip_A - strip_A_in, axis=2).mean(axis=1)  # (N,)
    step_B = np.linalg.norm(strip_B_in - strip_B, axis=2).mean(axis=1)  # (N,)
    cross_l2 = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * cos_aln)).mean(axis=2)  # since tokens are unit-norm
    latent_step_diff = np.abs(cross_l2 - 0.5 * (step_A[:, None] + step_B[None, :]))

    # Global piece CLS cosine
    cls_cos = cls_tokens @ cls_tokens.T

    # Context / Sinkhorn margins on D_cos and D_ext
    D_cos = np.clip(1.0 - cos_mean, 0.0, 2.0).astype(np.float64)
    D_ext = np.clip(1.0 - cos_ext, 0.0, 2.0).astype(np.float64)
    np.fill_diagonal(D_cos, np.inf)
    np.fill_diagonal(D_ext, np.inf)

    feats: list[np.ndarray] = [
        cos_mean,
        cos_min,
        cos_max,
        cos_ext,
        cos_shift_max,
        latent_step_diff,
        cls_cos,
    ]
    names = [
        "dino_cos_mean",
        "dino_cos_min",
        "dino_cos_max",
        "dino_cos_extrap",
        "dino_cos_shift_max",
        "dino_latent_step_diff",
        "dino_cls_cos",
    ]

    for D_mat, pfx in ((D_cos, "dino_cos"), (D_ext, "dino_ext")):
        alt_r = np.partition(D_mat, min(1, n - 1), axis=1)[:, min(1, n - 1)]
        alt_c = np.partition(D_mat, min(1, n - 1), axis=0)[min(1, n - 1), :]
        rr = np.clip(D_mat / (alt_r[:, None] + EPS), 0.0, 10.0)
        rc = np.clip(D_mat / (alt_c[None, :] + EPS), 0.0, 10.0)
        P = sinkhorn_affinity(D_mat)
        snll = -np.log(np.clip(P, 1e-9, 1.0))

        order_r = np.argsort(D_mat, axis=1, kind="stable")
        rank_r = np.empty((n, n), dtype=np.float32)
        rank_r[np.arange(n)[:, None], order_r] = np.arange(n)[None, :] / max(1, n - 1)
        order_c = np.argsort(D_mat, axis=0, kind="stable")
        rank_c = np.empty((n, n), dtype=np.float32)
        rank_c[order_c, np.arange(n)[None, :]] = np.arange(n)[:, None] / max(1, n - 1)
        mrank = 0.5 * (rank_r + rank_c)

        feats.extend([rr, rc, snll, mrank])
        names.extend([f"{pfx}_ratio_row", f"{pfx}_ratio_col", f"{pfx}_sinkhorn_nll", f"{pfx}_mutual_rank"])

    cleaned = []
    for a in feats:
        arr = np.asarray(a, dtype=np.float32).copy()
        np.fill_diagonal(arr, 0.0)
        cleaned.append(arr)
    return np.stack(cleaned, axis=-1), names


def dinov2_seam_features(
    patch_grid: np.ndarray, cls_tokens: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return (XH_dino (N*N, F), XV_dino (N*N, F), feature_names)."""
    n = patch_grid.shape[0]
    XH, names = _dino_direction_feats(
        patch_grid[:, :, -1, :],
        patch_grid[:, :, -2, :],
        patch_grid[:, :, 0, :],
        patch_grid[:, :, 1, :],
        cls_tokens,
    )
    XV, _ = _dino_direction_feats(
        patch_grid[:, -1, :, :],
        patch_grid[:, -2, :, :],
        patch_grid[:, 0, :, :],
        patch_grid[:, 1, :, :],
        cls_tokens,
    )
    return XH.reshape(n * n, -1), XV.reshape(n * n, -1), names


def piece_descriptors(patch_grid: np.ndarray, cls_tokens: np.ndarray) -> np.ndarray:
    """1920-dim descriptor [cls, top_mean, bot_mean, left_mean, right_mean]."""
    top = _l2_norm(patch_grid[:, 0, :, :].mean(axis=1), axis=-1)
    bot = _l2_norm(patch_grid[:, -1, :, :].mean(axis=1), axis=-1)
    left = _l2_norm(patch_grid[:, :, 0, :].mean(axis=1), axis=-1)
    right = _l2_norm(patch_grid[:, :, -1, :].mean(axis=1), axis=-1)
    return np.concatenate([cls_tokens, top, bot, left, right], axis=1).astype(np.float32)


@dataclass
class DinoPositionPrior:
    """Unary absolute position (y, x) + 4 outer-border probes trained on DINOv2 descriptors."""

    reg_y: Ridge
    reg_x: Ridge
    clf_top: LogisticRegression
    clf_bot: LogisticRegression
    clf_left: LogisticRegression
    clf_right: LogisticRegression

    @classmethod
    def fit(
        cls,
        descriptors: np.ndarray,
        norm_y: np.ndarray,
        norm_x: np.ndarray,
        is_top: np.ndarray,
        is_bot: np.ndarray,
        is_left: np.ndarray,
        is_right: np.ndarray,
    ) -> "DinoPositionPrior":
        reg_y = Ridge(alpha=100.0).fit(descriptors, norm_y)
        reg_x = Ridge(alpha=100.0).fit(descriptors, norm_x)
        clf_top = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced").fit(descriptors, is_top)
        clf_bot = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced").fit(descriptors, is_bot)
        clf_left = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced").fit(descriptors, is_left)
        clf_right = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced").fit(descriptors, is_right)
        return cls(
            reg_y=reg_y,
            reg_x=reg_x,
            clf_top=clf_top,
            clf_bot=clf_bot,
            clf_left=clf_left,
            clf_right=clf_right,
        )

    def predict_unary(self, patch_grid: np.ndarray, cls_tokens: np.ndarray, rows: int, cols: int) -> np.ndarray:
        """Return (N, rows, cols) standardized unary cost matrix U[i, r, c]."""
        desc = piece_descriptors(patch_grid, cls_tokens)
        n = desc.shape[0]
        y_hat = np.clip(self.reg_y.predict(desc), 0.0, 1.0)
        x_hat = np.clip(self.reg_x.predict(desc), 0.0, 1.0)

        p_top = np.clip(self.clf_top.predict_proba(desc)[:, 1], 1e-4, 1.0 - 1e-4)
        p_bot = np.clip(self.clf_bot.predict_proba(desc)[:, 1], 1e-4, 1.0 - 1e-4)
        p_left = np.clip(self.clf_left.predict_proba(desc)[:, 1], 1e-4, 1.0 - 1e-4)
        p_right = np.clip(self.clf_right.predict_proba(desc)[:, 1], 1e-4, 1.0 - 1e-4)

        ry = np.linspace(0.0, 1.0, max(2, rows), dtype=np.float32)[:rows]
        cx = np.linspace(0.0, 1.0, max(2, cols), dtype=np.float32)[:cols]

        U = (y_hat[:, None, None] - ry[None, :, None]) ** 2 + (x_hat[:, None, None] - cx[None, None, :]) ** 2
        # Border reward/penalty (lower cost when predicted border piece is placed on outer edge)
        U[:, 0, :] += -0.15 * np.log(p_top)[:, None]
        U[:, -1, :] += -0.15 * np.log(p_bot)[:, None]
        U[:, :, 0] += -0.15 * np.log(p_left)[:, None]
        U[:, :, -1] += -0.15 * np.log(p_right)[:, None]

        # Standardize per puzzle so unary_weight has consistent scale across grid sizes
        U = (U - U.mean()) / (U.std() + 1e-6)
        return U.astype(np.float64)
