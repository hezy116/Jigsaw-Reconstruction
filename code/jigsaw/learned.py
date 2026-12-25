"""Learned seam compatibility with grouped cross-validation.

A HistGradientBoosting classifier is trained on handcrafted boundary-pair
features.  Splits are grouped by ``object_id``: all three grids of a painting
stay in the same fold, so a puzzle's source image is never seen during
training.  The model's score is optionally rank-fused with MGC.

This is deliberately lightweight: the dataset has only 23 source images and
~4.6k true adjacent pairs across 18 training images, so a CNN is not on the
critical path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .compat import CompatMatrices


EPS = 1e-6


@dataclass
class FeatureBundle:
    piece_ids: list[int]
    rows: int
    cols: int
    X_H: np.ndarray  # (N*N, F)
    X_V: np.ndarray
    y_H: np.ndarray  # (N*N,)
    y_V: np.ndarray


def _labels(gt: dict[int, tuple[int, int]], piece_ids: list[int], rows: int, cols: int):
    n = len(piece_ids)
    idx = {pid: i for i, pid in enumerate(piece_ids)}
    inv = {slot: pid for pid, slot in gt.items()}
    yH = np.zeros((n, n), dtype=np.int8)
    yV = np.zeros((n, n), dtype=np.int8)
    for r in range(rows):
        for c in range(cols):
            pid = inv.get((r, c))
            if pid is None:
                continue
            i = idx[pid]
            if c + 1 < cols:
                yH[i, idx[inv[(r, c + 1)]]] = 1
            if r + 1 < rows:
                yV[i, idx[inv[(r + 1, c)]]] = 1
    return yH, yV


def _side_pixels(images: np.ndarray, kind: str) -> np.ndarray:
    if kind == "right":
        return images[:, :, -1, :]
    if kind == "left":
        return images[:, :, 0, :]
    if kind == "bottom":
        return images[:, -1, :, :]
    if kind == "top":
        return images[:, 0, :, :]
    raise ValueError(kind)


def _direction_features(A: np.ndarray, B: np.ndarray, D: np.ndarray) -> np.ndarray:
    """A/B: (N,L,3); D: (N,N) MGC cost for A->B.

    Returns (N,N,F) features.  The diagonal is left as zeros.
    """
    N = A.shape[0]
    cross = B[None, :, :, :] - A[:, None, :, :]  # (N,N,L,3)
    abs_cross = np.abs(cross)
    l1 = abs_cross.mean(axis=(2, 3))
    ssd = (cross * cross).mean(axis=(2, 3))
    signed = cross.mean(axis=2)  # (N,N,3)
    abs_std = abs_cross.std(axis=2).mean(axis=2)

    gradA = np.linalg.norm(A[:, 1:] - A[:, :-1], axis=2)  # (N,L-1)
    gradB = np.linalg.norm(B[:, 1:] - B[:, :-1], axis=2)
    gA = gradA.mean(axis=1)
    gB = gradB.mean(axis=1)
    edgeA = (gradA > 0.05).mean(axis=1)
    edgeB = (gradB > 0.05).mean(axis=1)

    meanA = A.mean(axis=1)
    meanB = B.mean(axis=1)
    color_diff = np.abs(meanB[None, :, :] - meanA[:, None, :])
    stdA = A.std(axis=1).mean(axis=1)
    stdB = B.std(axis=1).mean(axis=1)

    Ac = A - A.mean(axis=1, keepdims=True)
    Bc = B - B.mean(axis=1, keepdims=True)
    num = (Ac[None, :, :, :] * Bc[:, None, :, :]).mean(axis=2).mean(axis=2)
    den = Ac.std(axis=1).mean(axis=1)[:, None] * Bc.std(axis=1).mean(axis=1)[None, :]
    ncc = num / (den + EPS)

    alt_row = np.partition(D, 1, axis=1)[:, 1]
    alt_col = np.partition(D, 1, axis=0)[1, :]
    ratio_row = D / (alt_row[:, None] + EPS)
    ratio_col = D / (alt_col[None, :] + EPS)

    ones = np.ones(N, dtype=np.float32)
    feats = [
        l1,
        ssd,
        signed[:, :, 0],
        signed[:, :, 1],
        signed[:, :, 2],
        abs_std,
        np.outer(gA, ones),          # feature of the left/top piece i
        np.outer(ones, gB),          # feature of the right/bottom piece j
        np.outer(edgeA, ones),
        np.outer(ones, edgeB),
        color_diff[:, :, 0],
        color_diff[:, :, 1],
        color_diff[:, :, 2],
        np.outer(stdA, ones),
        np.outer(ones, stdB),
        ncc,
        ratio_row,
        ratio_col,
    ]
    out = np.stack([np.asarray(f, dtype=np.float32) for f in feats], axis=-1)
    return out


def extract_features(
    images: np.ndarray,
    C: CompatMatrices,
    gt: dict[int, tuple[int, int]] | None,
    rows: int,
    cols: int,
) -> FeatureBundle:
    A_r = _side_pixels(images, "right").astype(np.float32)
    B_l = _side_pixels(images, "left").astype(np.float32)
    A_b = _side_pixels(images, "bottom").astype(np.float32)
    B_t = _side_pixels(images, "top").astype(np.float32)
    n = C.n
    XH = _direction_features(A_r, B_l, C.H)
    XV = _direction_features(A_b, B_t, C.V)
    if gt is None:
        yH = np.zeros((n, n), dtype=np.int8)
        yV = np.zeros((n, n), dtype=np.int8)
    else:
        yH, yV = _labels(gt, C.piece_ids, rows, cols)
    XH = XH.reshape(n * n, -1)
    XV = XV.reshape(n * n, -1)
    return FeatureBundle(
        piece_ids=list(C.piece_ids),
        rows=rows,
        cols=cols,
        X_H=XH,
        X_V=XV,
        y_H=yH.reshape(-1),
        y_V=yV.reshape(-1),
    )


def _sample_training(
    bundles: dict[str, FeatureBundle],
    train_pids: Iterable[str],
    rng: np.random.Generator,
    neg_per_pos: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    Xs = []
    ys = []
    for pid in train_pids:
        b = bundles[pid]
        n = len(b.piece_ids)
        for X, y in ((b.X_H, b.y_H), (b.X_V, b.y_V)):
            offdiag = ~np.eye(n, dtype=bool).reshape(-1)
            pos_idx = np.flatnonzero((y == 1) & offdiag)
            neg_pool = np.flatnonzero((y == 0) & offdiag)
            if pos_idx.size == 0:
                continue
            n_neg = min(neg_pool.size, neg_per_pos * pos_idx.size)
            neg_idx = rng.choice(neg_pool, size=n_neg, replace=False)
            idx = np.concatenate([pos_idx, neg_idx])
            Xs.append(X[idx])
            ys.append(y[idx])
    if not Xs:
        raise RuntimeError("no training pairs")
    return np.vstack(Xs), np.concatenate(ys)


def _predict_cost(model, X: np.ndarray, n: int) -> np.ndarray:
    p = model.predict_proba(X)[:, 1]
    cost = -np.log(np.clip(p, 1e-6, 1.0 - 1e-6))
    M = cost.reshape(n, n).astype(np.float64)
    np.fill_diagonal(M, np.inf)
    return M


def _rank_normalize(M: np.ndarray) -> np.ndarray:
    out = np.empty_like(M, dtype=np.float64)
    finite = np.isfinite(M)
    vals = M[finite]
    if vals.size == 0:
        return out
    order = np.argsort(np.argsort(vals, kind="stable"), kind="stable")
    out[finite] = order / max(1, vals.size - 1)
    out[~finite] = np.inf
    return out


def fuse(
    C: CompatMatrices,
    L_H: np.ndarray,
    L_V: np.ndarray,
    alpha: float,
) -> CompatMatrices:
    """alpha=1 -> MGC only; alpha=0 -> learned only."""
    with np.errstate(invalid="ignore"):
        H = alpha * _rank_normalize(C.H) + (1.0 - alpha) * _rank_normalize(L_H)
        V = alpha * _rank_normalize(C.V) + (1.0 - alpha) * _rank_normalize(L_V)
    H[~np.isfinite(H)] = np.inf
    V[~np.isfinite(V)] = np.inf
    np.fill_diagonal(H, np.inf)
    np.fill_diagonal(V, np.inf)
    return CompatMatrices(H=H, V=V, piece_ids=list(C.piece_ids), method=f"fused_{alpha}")


def train_model(
    bundles: dict[str, FeatureBundle],
    train_pids: Iterable[str],
    *,
    seed: int = 0,
    neg_per_pos: int = 4,
):
    rng = np.random.default_rng(seed + 17)
    X, y = _sample_training(bundles, train_pids, rng, neg_per_pos=neg_per_pos)
    model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=seed,
    )
    model.fit(X, y)
    return model


def predict_bundle(model, bundle: FeatureBundle) -> tuple[np.ndarray, np.ndarray]:
    n = len(bundle.piece_ids)
    LH = _predict_cost(model, bundle.X_H, n)
    LV = _predict_cost(model, bundle.X_V, n)
    return LH, LV


def save_model(model, path: str | Path) -> None:
    import joblib

    joblib.dump(model, path)


def load_model(path: str | Path):
    import joblib

    return joblib.load(path)


def grouped_folds(object_ids: list[str], n_splits: int = 5, seed: int = 0) -> list[set[str]]:
    uniq = sorted(set(object_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    folds = [set() for _ in range(n_splits)]
    for i, obj in enumerate(uniq):
        folds[i % n_splits].add(obj)
    return folds


def train_oof(
    bundles: dict[str, FeatureBundle],
    object_of: dict[str, str],
    *,
    n_splits: int = 5,
    seed: int = 0,
    neg_per_pos: int = 4,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict]:
    """Return OOF learned cost matrices and pair-ranking metrics."""
    pids = sorted(bundles)
    folds = grouped_folds([object_of[p] for p in pids], n_splits=n_splits, seed=seed)
    oof: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    top1_h = top1_v = 0.0
    mrr_h = mrr_v = 0.0
    n_h = n_v = 0
    for fold in folds:
        test_pids = [p for p in pids if object_of[p] in fold]
        train_pids = [p for p in pids if object_of[p] not in fold]
        rng = np.random.default_rng(seed + 17)
        X, y = _sample_training(bundles, train_pids, rng, neg_per_pos=neg_per_pos)
        model = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=seed,
        )
        model.fit(X, y)
        for pid in test_pids:
            b = bundles[pid]
            n = len(b.piece_ids)
            LH = _predict_cost(model, b.X_H, n)
            LV = _predict_cost(model, b.X_V, n)
            oof[pid] = (LH, LV)
            # Pair metrics (true pairs only).
            for M, ytrue, is_h in ((LH, b.y_H, True), (LV, b.y_V, False)):
                true_idx = np.flatnonzero(ytrue == 1)
                if true_idx.size == 0:
                    continue
                order = np.argsort(M, axis=1, kind="stable")
                ranks = np.empty(len(true_idx))
                for k, flat in enumerate(true_idx):
                    i, j = divmod(int(flat), n)
                    ranks[k] = int(np.where(order[i] == j)[0][0])
                t1 = float((ranks == 0).mean())
                mr = float((1.0 / (ranks + 1)).mean())
                if is_h:
                    top1_h += t1 * len(true_idx)
                    mrr_h += mr * len(true_idx)
                    n_h += len(true_idx)
                else:
                    top1_v += t1 * len(true_idx)
                    mrr_v += mr * len(true_idx)
                    n_v += len(true_idx)
    metrics = {
        "top1_h": top1_h / max(1, n_h),
        "top1_v": top1_v / max(1, n_v),
        "mrr_h": mrr_h / max(1, n_h),
        "mrr_v": mrr_v / max(1, n_v),
        "n_true_h": n_h,
        "n_true_v": n_v,
    }
    return oof, metrics
