"""Multi-scale, gap-aware, and photometric-invariant seam features (v2).

Extracts ~44 vectorized features per ordered piece pair (i -> j) for both
horizontal (right -> left) and vertical (bottom -> top) seams, plus
two-stage hard-negative mining HistGradientBoosting training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .compat import CompatMatrices, mgc_matrices
from .learned import _labels

EPS = 1e-6


@dataclass
class FeatureBundleV2:
    piece_ids: list[int]
    rows: int
    cols: int
    X_H: np.ndarray  # (N*N, F)
    X_V: np.ndarray  # (N*N, F)
    y_H: np.ndarray  # (N*N,)
    y_V: np.ndarray  # (N*N,)
    C_mgc: CompatMatrices
    C_lab: CompatMatrices
    feature_names: list[str]


@dataclass
class HGBEnsembleV2:
    models: list[HistGradientBoostingClassifier]
    feature_names: list[str]


def sinkhorn_affinity(D: np.ndarray, tau: float | None = None, n_iter: int = 15) -> np.ndarray:
    """Log-domain Sinkhorn-Knopp converting a cost matrix to doubly-stochastic probs."""
    n = D.shape[0]
    if n <= 1:
        return np.zeros_like(D, dtype=np.float64)
    offdiag = ~np.eye(n, dtype=bool)
    vals = D[offdiag]
    finite_vals = vals[np.isfinite(vals)]
    if finite_vals.size == 0:
        return np.zeros_like(D, dtype=np.float64)
    if tau is None:
        q25, q75 = np.percentile(finite_vals, [25, 75])
        tau = float(max(1e-3, 0.25 * (q75 - q25), 0.1 * np.median(np.abs(finite_vals))))

    log_K = -np.asarray(D, dtype=np.float64) / tau
    log_K[~np.isfinite(log_K)] = -1e9
    np.fill_diagonal(log_K, -1e9)

    # Subtract row max for numerical stability before Sinkhorn
    row_max = np.max(log_K, axis=1, keepdims=True)
    log_K = log_K - np.where(np.isfinite(row_max), row_max, 0.0)
    np.fill_diagonal(log_K, -1e9)

    for _ in range(n_iter):
        # Row log-sum-exp normalization
        m_r = np.max(log_K, axis=1, keepdims=True)
        lse_r = m_r + np.log(np.sum(np.exp(log_K - m_r), axis=1, keepdims=True) + 1e-30)
        log_K = log_K - lse_r
        np.fill_diagonal(log_K, -1e9)
        # Col log-sum-exp normalization
        m_c = np.max(log_K, axis=0, keepdims=True)
        lse_c = m_c + np.log(np.sum(np.exp(log_K - m_c), axis=0, keepdims=True) + 1e-30)
        log_K = log_K - lse_c
        np.fill_diagonal(log_K, -1e9)

    P = np.exp(np.clip(log_K, -40.0, 0.0))
    np.fill_diagonal(P, 0.0)
    return P


def _rgb_to_lab_float(images: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB (N,H,W,3) to float32 [0,1]-scaled Lab (N,H,W,3)."""
    out = np.empty(images.shape, dtype=np.float32)
    for i, im in enumerate(images):
        blur = cv2.GaussianBlur(im, (0, 0), sigmaX=1.0)
        lab = cv2.cvtColor(blur, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab[:, :, 0] /= 255.0
        lab[:, :, 1] = (lab[:, :, 1] - 128.0) / 127.0
        lab[:, :, 2] = (lab[:, :, 2] - 128.0) / 127.0
        out[i] = lab
    return out


def _mgc_on_float(x: np.ndarray, piece_ids: list[int], width: int = 1, eps: float = 1e-4) -> CompatMatrices:
    """Run MGC on pre-normalized float32 (N,H,W,3) images."""
    from .compat import _edge_gradient_samples, _gradient_stats, _mahalanobis_pairs

    n, h, w = x.shape[:3]
    width = max(1, min(width, w - 1, h - 1))

    g_right = _edge_gradient_samples(x, "right", width)
    g_left = _edge_gradient_samples(x, "left", width)
    mu_r, inv_r = _gradient_stats(g_right, eps)
    mu_l, inv_l = _gradient_stats(g_left, eps)
    cross_h = x[:, None, :, 0, :] - x[:, :, -1, :][None, :, :, :]  # wait: keep exact i->j order!
    # Right of i: x[i, :, -1, :], Left of j: x[j, :, 0, :]
    right_pix = x[:, :, -1, :]
    left_pix = x[:, :, 0, :]
    cross_h = left_pix[None, :, :, :] - right_pix[:, None, :, :]
    C_H = _mahalanobis_pairs(cross_h, mu_r, inv_r, mode="left") + _mahalanobis_pairs(cross_h, mu_l, inv_l, mode="right")

    g_bottom = _edge_gradient_samples(x, "bottom", width)
    g_top = _edge_gradient_samples(x, "top", width)
    mu_b, inv_b = _gradient_stats(g_bottom, eps)
    mu_t, inv_t = _gradient_stats(g_top, eps)
    bottom_pix = x[:, -1, :, :]
    top_pix = x[:, 0, :, :]
    cross_v = top_pix[None, :, :, :] - bottom_pix[:, None, :, :]
    C_V = _mahalanobis_pairs(cross_v, mu_b, inv_b, mode="left") + _mahalanobis_pairs(cross_v, mu_t, inv_t, mode="right")

    np.fill_diagonal(C_H, np.inf)
    np.fill_diagonal(C_V, np.inf)
    return CompatMatrices(H=C_H, V=C_V, piece_ids=list(piece_ids), method="mgc_float")


def _fit_strip_linear(strip: np.ndarray, is_first_side: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit 1D linear regression along normal axis of a border strip.

    strip: (N, L, k, C) ordered from outer-inward for second side, or inner-outward for first side.
    For first side (right/bottom): t = [-(k-1), ..., 0], outermost is t=0.
    For second side (left/top): t = [0, 1, ..., k-1], outermost is t=0.
    Returns (mean_val (N, L, C), slope (N, L, C), t_mean).
    """
    k = strip.shape[2]
    if is_first_side:
        t = np.arange(-(k - 1), 1, dtype=np.float32)
    else:
        t = np.arange(0, k, dtype=np.float32)
    t_mean = float(t.mean())
    dt = t - t_mean
    denom = float(np.sum(dt * dt)) + EPS
    w = (dt / denom)[None, None, :, None]
    mean_val = strip.mean(axis=2)
    slope = np.sum(strip * w, axis=2)
    return mean_val, slope, t_mean


def _sobel_profiles(images_u8: np.ndarray, side: str, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract (N, L) edge magnitude and (N, L, 2) weighted orientation (cos2t, sin2t)."""
    n, h, w = images_u8.shape[:3]
    mags = []
    orients = []
    for i in range(n):
        gray = cv2.cvtColor(images_u8[i], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        # Double-angle orientation vector weighted by magnitude
        mag_sq = mag * mag + EPS
        c2 = (gx * gx - gy * gy) / mag_sq
        s2 = (2.0 * gx * gy) / mag_sq
        ori = np.stack([c2 * mag, s2 * mag], axis=-1)
        if side == "right":
            m_strip = mag[:, w - k : w].mean(axis=1)
            o_strip = ori[:, w - k : w, :].mean(axis=1)
        elif side == "left":
            m_strip = mag[:, :k].mean(axis=1)
            o_strip = ori[:, :k, :].mean(axis=1)
        elif side == "bottom":
            m_strip = mag[h - k : h, :].mean(axis=0)
            o_strip = ori[h - k : h, :, :].mean(axis=0)
        else:  # top
            m_strip = mag[:k, :].mean(axis=0)
            o_strip = ori[:k, :, :].mean(axis=0)
        mags.append(m_strip)
        orients.append(o_strip)
    return np.stack(mags, axis=0), np.stack(orients, axis=0)


def _matrix_context_features(D: np.ndarray, prefix: str) -> tuple[list[np.ndarray], list[str]]:
    n = D.shape[0]
    D_clean = np.asarray(D, dtype=np.float64).copy()
    np.fill_diagonal(D_clean, np.inf)
    # Replace any remaining inf on off-diag with large finite number
    off = ~np.eye(n, dtype=bool)
    fin = D_clean[off]
    fin = fin[np.isfinite(fin)]
    cap = float(np.max(fin) * 2.0) if fin.size else 1.0
    D_fin = np.where(np.isfinite(D_clean), D_clean, cap)
    np.fill_diagonal(D_fin, np.inf)

    alt_row = np.partition(D_fin, min(1, n - 1), axis=1)[:, min(1, n - 1)]
    alt_col = np.partition(D_fin, min(1, n - 1), axis=0)[min(1, n - 1), :]
    ratio_row = np.clip(D_fin / (alt_row[:, None] + EPS), 0.0, 10.0)
    ratio_col = np.clip(D_fin / (alt_col[None, :] + EPS), 0.0, 10.0)

    P = sinkhorn_affinity(D_fin)
    sink_nll = -np.log(np.clip(P, 1e-9, 1.0))

    order_r = np.argsort(D_fin, axis=1, kind="stable")
    rank_r = np.empty((n, n), dtype=np.float32)
    rank_r[np.arange(n)[:, None], order_r] = np.arange(n)[None, :] / max(1, n - 1)

    order_c = np.argsort(D_fin, axis=0, kind="stable")
    rank_c = np.empty((n, n), dtype=np.float32)
    rank_c[order_c, np.arange(n)[None, :]] = np.arange(n)[:, None] / max(1, n - 1)
    mutual_rank = 0.5 * (rank_r + rank_c)

    for arr in (ratio_row, ratio_col, sink_nll, mutual_rank):
        np.fill_diagonal(arr, 0.0)

    names = [
        f"{prefix}_ratio_row",
        f"{prefix}_ratio_col",
        f"{prefix}_sinkhorn_nll",
        f"{prefix}_mutual_rank",
    ]
    return [
        ratio_row.astype(np.float32),
        ratio_col.astype(np.float32),
        sink_nll.astype(np.float32),
        mutual_rank.astype(np.float32),
    ], names


def _zscore_ncc(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A, B: (N, L, C). Returns (z_l1, z_ssd, ncc) of shape (N, N)."""
    Ac = A - A.mean(axis=1, keepdims=True)
    Bc = B - B.mean(axis=1, keepdims=True)
    stdA = A.std(axis=1, keepdims=True) + 1e-3
    stdB = B.std(axis=1, keepdims=True) + 1e-3
    Az = Ac / stdA
    Bz = Bc / stdB
    diff_z = Bz[None, :, :, :] - Az[:, None, :, :]
    z_l1 = np.abs(diff_z).mean(axis=(2, 3))
    z_ssd = (diff_z * diff_z).mean(axis=(2, 3))
    ncc = (Az[:, None, :, :] * Bz[None, :, :, :]).mean(axis=(2, 3))
    return z_l1, z_ssd, ncc


def _direction_features_v2(
    rgb_f: np.ndarray,
    lab_f: np.ndarray,
    images_u8: np.ndarray,
    D_mgc_w1: np.ndarray,
    D_mgc_w3: np.ndarray,
    D_mgc_lab: np.ndarray,
    direction: str,
) -> tuple[np.ndarray, list[str]]:
    """Extract (N, N, F) features for 'H' (right->left) or 'V' (bottom->top)."""
    n, h, w = rgb_f.shape[:3]
    extent = w if direction == "H" else h
    k_ext = max(2, min(6, extent // 2))
    k_str = max(2, min(4, extent // 2))

    if direction == "H":
        strip_A_rgb = rgb_f[:, :, w - k_ext : w, :]          # (N, H, k, 3)
        strip_B_rgb = rgb_f[:, :, :k_ext, :]
        strip_A_lab = lab_f[:, :, w - k_ext : w, :]
        strip_B_lab = lab_f[:, :, :k_ext, :]
        w4_A = rgb_f[:, :, w - k_str : w, :].mean(axis=2)    # (N, H, 3)
        w4_B = rgb_f[:, :, :k_str, :].mean(axis=2)
        mag_A, ori_A = _sobel_profiles(images_u8, "right", k_str)
        mag_B, ori_B = _sobel_profiles(images_u8, "left", k_str)
    else:
        strip_A_rgb = np.transpose(rgb_f[:, h - k_ext : h, :, :], (0, 2, 1, 3))  # (N, W, k, 3)
        strip_B_rgb = np.transpose(rgb_f[:, :k_ext, :, :], (0, 2, 1, 3))
        strip_A_lab = np.transpose(lab_f[:, h - k_ext : h, :, :], (0, 2, 1, 3))
        strip_B_lab = np.transpose(lab_f[:, :k_ext, :, :], (0, 2, 1, 3))
        w4_A = rgb_f[:, h - k_str : h, :, :].mean(axis=1)    # (N, W, 3)
        w4_B = rgb_f[:, :k_str, :, :].mean(axis=1)
        mag_A, ori_A = _sobel_profiles(images_u8, "bottom", k_str)
        mag_B, ori_B = _sobel_profiles(images_u8, "top", k_str)

    feats: list[np.ndarray] = []
    names: list[str] = []

    def add(arr: np.ndarray, name: str) -> None:
        a = np.asarray(arr, dtype=np.float32).copy()
        np.fill_diagonal(a, 0.0)
        feats.append(a)
        names.append(name)

    # 1. Multi-scale MGC (capped for tree stability)
    for mat, nm in [(D_mgc_w1, "mgc_w1"), (D_mgc_w3, "mgc_w3"), (D_mgc_lab, "mgc_lab")]:
        m = np.where(np.isfinite(mat), np.clip(mat, 0.0, 1e4), 1e4)
        add(m, nm)

    # 2. Gap-aware linear extrapolation for gaps g in {0, 2, 4, 8}
    mA, sA, tA = _fit_strip_linear(strip_A_rgb, is_first_side=True)
    mB, sB, tB = _fit_strip_linear(strip_B_rgb, is_first_side=False)
    mA_lab, sA_lab, tA_lab = _fit_strip_linear(strip_A_lab, is_first_side=True)
    mB_lab, sB_lab, tB_lab = _fit_strip_linear(strip_B_lab, is_first_side=False)

    extrap_l1_g4 = None
    for g in (0.0, 2.0, 4.0, 8.0):
        step_A = 0.5 + 0.5 * g - tA
        step_B = -(0.5 + 0.5 * g) - tB
        pA = np.clip(mA + sA * step_A, 0.0, 1.0)
        pB = np.clip(mB + sB * step_B, 0.0, 1.0)
        diff = pB[None, :, :, :] - pA[:, None, :, :]
        l1_g = np.abs(diff).mean(axis=(2, 3))
        l2_g = (diff * diff).mean(axis=(2, 3))
        add(l1_g, f"extrap_l1_g{int(g)}")
        add(l2_g, f"extrap_l2_g{int(g)}")
        if g == 4.0:
            extrap_l1_g4 = l1_g
        if g in (0.0, 4.0):
            pA_ab = np.clip(mA_lab[:, :, 1:] + sA_lab[:, :, 1:] * (0.5 + 0.5 * g - tA_lab), -1.0, 1.0)
            pB_ab = np.clip(mB_lab[:, :, 1:] + sB_lab[:, :, 1:] * (-(0.5 + 0.5 * g) - tB_lab), -1.0, 1.0)
            ab_l1 = np.abs(pB_ab[None, :, :, :] - pA_ab[:, None, :, :]).mean(axis=(2, 3))
            add(ab_l1, f"extrap_lab_ab_g{int(g)}")

    # 3. Photometric-invariant border features (w=1 and w=4)
    w1_A = strip_A_rgb[:, :, -1, :]
    w1_B = strip_B_rgb[:, :, 0, :]
    z1_l1, z1_ssd, z1_ncc = _zscore_ncc(w1_A, w1_B)
    z4_l1, z4_ssd, z4_ncc = _zscore_ncc(w4_A, w4_B)
    add(z1_l1, "zscore_l1_w1")
    add(z1_ssd, "zscore_ssd_w1")
    add(z1_ncc, "zscore_ncc_w1")
    add(z4_l1, "zscore_l1_w4")
    add(z4_ssd, "zscore_ssd_w4")
    add(z4_ncc, "zscore_ncc_w4")

    # Lab chroma w=1 L1 and mean chroma diff
    lab1_A = strip_A_lab[:, :, -1, 1:]
    lab1_B = strip_B_lab[:, :, 0, 1:]
    add(np.abs(lab1_B[None, :, :, :] - lab1_A[:, None, :, :]).mean(axis=(2, 3)), "lab_ab_l1_w1")
    mean_ab_A = lab1_A.mean(axis=1)
    mean_ab_B = lab1_B.mean(axis=1)
    add(np.abs(mean_ab_B[None, :, 0] - mean_ab_A[:, None, 0]), "lab_a_mean_diff")
    add(np.abs(mean_ab_B[None, :, 1] - mean_ab_A[:, None, 1]), "lab_b_mean_diff")

    std_A = w1_A.std(axis=1).mean(axis=1)
    std_B = w1_B.std(axis=1).mean(axis=1)
    contrast_ratio = np.abs(std_B[None, :] - std_A[:, None]) / (std_A[:, None] + std_B[None, :] + 1e-3)
    add(contrast_ratio, "contrast_ratio")
    grad_A = np.linalg.norm(w1_A[:, 1:] - w1_A[:, :-1], axis=2).mean(axis=1)
    grad_B = np.linalg.norm(w1_B[:, 1:] - w1_B[:, :-1], axis=2).mean(axis=1)
    ones = np.ones(n, dtype=np.float32)
    add(np.outer(grad_A, ones), "grad_mean_A")
    add(np.outer(ones, grad_B), "grad_mean_B")

    # 4. Structure / Sobel contour continuity
    mAc = mag_A - mag_A.mean(axis=1, keepdims=True)
    mBc = mag_B - mag_B.mean(axis=1, keepdims=True)
    m_den = (mag_A.std(axis=1)[:, None] * mag_B.std(axis=1)[None, :]) + 1e-4
    sobel_ncc = (mAc[:, None, :] * mBc[None, :, :]).mean(axis=2) / m_den
    add(sobel_ncc, "sobel_profile_ncc")

    ori_norm_A = ori_A / (np.linalg.norm(ori_A, axis=2, keepdims=True) + 1e-4)
    ori_norm_B = ori_B / (np.linalg.norm(ori_B, axis=2, keepdims=True) + 1e-4)
    ori_cos = (ori_norm_A[:, None, :, :] * ori_norm_B[None, :, :, :]).sum(axis=3).mean(axis=2)
    add(ori_cos, "sobel_orient_cos")

    # 5. 1D FFT texture frequency continuity along seam
    gray_A = w4_A.mean(axis=2)
    gray_B = w4_B.mean(axis=2)
    fft_A = np.log1p(np.abs(np.fft.rfft(gray_A - gray_A.mean(axis=1, keepdims=True), axis=1))[:, :32])
    fft_B = np.log1p(np.abs(np.fft.rfft(gray_B - gray_B.mean(axis=1, keepdims=True), axis=1))[:, :32])
    fft_l1 = np.abs(fft_B[None, :, :] - fft_A[:, None, :]).mean(axis=2)
    add(fft_l1, "fft_1d_l1")

    # 6. Global Matrix Context / Sinkhorn Margins
    for base_D, prefix in [
        (D_mgc_w1, "mgc_w1"),
        (D_mgc_lab, "mgc_lab"),
        (extrap_l1_g4, "extrap_g4"),
        (z4_l1, "zscore_w4"),
    ]:
        ctx_arrs, ctx_names = _matrix_context_features(base_D, prefix)
        for arr, nm in zip(ctx_arrs, ctx_names):
            add(arr, nm)

    out = np.stack(feats, axis=-1)
    return out, names


def extract_features_v2(
    images: np.ndarray,
    piece_ids: list[int],
    gt: dict[int, tuple[int, int]] | None,
    rows: int,
    cols: int,
) -> FeatureBundleV2:
    """Extract v2 multi-scale seam features for all ordered pairs."""
    rgb_f = images.astype(np.float32) / 255.0
    lab_f = _rgb_to_lab_float(images)

    C_mgc_w1 = mgc_matrices(images, width=1, piece_ids=piece_ids)
    C_mgc_w3 = mgc_matrices(images, width=3, piece_ids=piece_ids)
    C_mgc_lab = _mgc_on_float(lab_f, piece_ids=piece_ids, width=1)

    XH, names = _direction_features_v2(
        rgb_f, lab_f, images, C_mgc_w1.H, C_mgc_w3.H, C_mgc_lab.H, "H"
    )
    XV, _ = _direction_features_v2(
        rgb_f, lab_f, images, C_mgc_w1.V, C_mgc_w3.V, C_mgc_lab.V, "V"
    )
    n = len(piece_ids)
    if gt is None:
        yH = np.zeros((n, n), dtype=np.int8)
        yV = np.zeros((n, n), dtype=np.int8)
    else:
        yH, yV = _labels(gt, piece_ids, rows, cols)

    return FeatureBundleV2(
        piece_ids=list(piece_ids),
        rows=rows,
        cols=cols,
        X_H=XH.reshape(n * n, -1),
        X_V=XV.reshape(n * n, -1),
        y_H=yH.reshape(-1),
        y_V=yV.reshape(-1),
        C_mgc=C_mgc_w1,
        C_lab=C_mgc_lab,
        feature_names=names,
    )


def _sample_stage1(
    bundles: dict[str, FeatureBundleV2],
    train_pids: Iterable[str],
    rng: np.random.Generator,
    neg_per_pos: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    Xs, ys = [], []
    for pid in train_pids:
        b = bundles[pid]
        n = len(b.piece_ids)
        offdiag = ~np.eye(n, dtype=bool).reshape(-1)
        for X, y in ((b.X_H, b.y_H), (b.X_V, b.y_V)):
            pos_idx = np.flatnonzero((y == 1) & offdiag)
            neg_pool = np.flatnonzero((y == 0) & offdiag)
            if pos_idx.size == 0 or neg_pool.size == 0:
                continue
            n_neg = min(neg_pool.size, neg_per_pos * pos_idx.size)
            neg_idx = rng.choice(neg_pool, size=n_neg, replace=False)
            idx = np.concatenate([pos_idx, neg_idx])
            Xs.append(X[idx])
            ys.append(y[idx])
    return np.vstack(Xs), np.concatenate(ys)


def _sample_hard_negatives(
    stage1_model: HistGradientBoostingClassifier,
    bundles: dict[str, FeatureBundleV2],
    train_pids: Iterable[str],
    rng: np.random.Generator,
    hard_per_piece: int = 6,
    rand_per_pos: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    Xs, ys = [], []
    for pid in train_pids:
        b = bundles[pid]
        n = len(b.piece_ids)
        offdiag = ~np.eye(n, dtype=bool).reshape(-1)
        for X, y in ((b.X_H, b.y_H), (b.X_V, b.y_V)):
            pos_idx = np.flatnonzero((y == 1) & offdiag)
            if pos_idx.size == 0:
                continue
            probs = stage1_model.predict_proba(X)[:, 1].reshape(n, n)
            y_mat = y.reshape(n, n)
            hard_idx_list = []
            for i in range(n):
                row_p = probs[i].copy()
                row_p[i] = -1.0
                row_p[y_mat[i] == 1] = -1.0
                top_neg = np.argsort(row_p)[::-1][:hard_per_piece]
                for j in top_neg:
                    if row_p[j] >= 0.0:
                        hard_idx_list.append(i * n + int(j))
            hard_idx = np.unique(np.asarray(hard_idx_list, dtype=np.int64))
            neg_pool = np.flatnonzero((y == 0) & offdiag)
            n_rand = min(neg_pool.size, rand_per_pos * pos_idx.size)
            rand_idx = rng.choice(neg_pool, size=n_rand, replace=False) if n_rand > 0 else np.empty(0, dtype=np.int64)
            neg_idx = np.unique(np.concatenate([hard_idx, rand_idx]))
            idx = np.concatenate([pos_idx, neg_idx])
            Xs.append(X[idx])
            ys.append(y[idx])
    return np.vstack(Xs), np.concatenate(ys)


def train_hgb_v2(
    bundles: dict[str, FeatureBundleV2],
    train_pids: Iterable[str],
    *,
    seed: int = 0,
) -> HGBEnsembleV2:
    """Two-stage hard-negative mining HGB ensemble."""
    pids = list(train_pids)
    rng = np.random.default_rng(seed + 101)
    X1, y1 = _sample_stage1(bundles, pids, rng, neg_per_pos=4)
    stage1 = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.06,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=seed,
    )
    stage1.fit(X1, y1)

    X2, y2 = _sample_hard_negatives(stage1, bundles, pids, rng, hard_per_piece=6, rand_per_pos=2)
    models = []
    for s_off in (0, 7):
        m = HistGradientBoostingClassifier(
            max_iter=350,
            learning_rate=0.05,
            max_leaf_nodes=63,
            l2_regularization=1.5,
            random_state=seed + s_off,
        )
        m.fit(X2, y2)
        models.append(m)

    feat_names = bundles[pids[0]].feature_names if pids else []
    return HGBEnsembleV2(models=models, feature_names=feat_names)


def predict_hgb_v2(model: HGBEnsembleV2, bundle: FeatureBundleV2) -> CompatMatrices:
    """Predict compatibility matrices (-log p) using HGBEnsembleV2."""
    n = len(bundle.piece_ids)
    pH = np.mean([m.predict_proba(bundle.X_H)[:, 1] for m in model.models], axis=0)
    pV = np.mean([m.predict_proba(bundle.X_V)[:, 1] for m in model.models], axis=0)
    LH = -np.log(np.clip(pH, 1e-6, 1.0 - 1e-6)).reshape(n, n).astype(np.float64)
    LV = -np.log(np.clip(pV, 1e-6, 1.0 - 1e-6)).reshape(n, n).astype(np.float64)
    np.fill_diagonal(LH, np.inf)
    np.fill_diagonal(LV, np.inf)
    return CompatMatrices(H=LH, V=LV, piece_ids=list(bundle.piece_ids), method="hgb_v2")


def save_model_v2(model: HGBEnsembleV2, path: str | Path) -> None:
    import joblib

    joblib.dump(model, path)


def load_model_v2(path: str | Path) -> HGBEnsembleV2:
    import joblib

    return joblib.load(path)
