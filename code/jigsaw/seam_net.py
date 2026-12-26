"""PyTorch SeamNet-2D: Dilated 2D CNN for cross-gap & drift-invariant seam matching.

Extracts 20px border strips along all 4 sides of each piece, builds a 6-channel
(raw centered RGB + per-strip Z-score normalized RGB) representation, and scores
concatenated seam patches (B, 6, 64, 40) with a dilated residual 2D ConvNet.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .compat import CompatMatrices


def extract_6ch_strips(
    images_u8: np.ndarray,
    *,
    strip_w: int = 20,
    seam_len: int = 64,
) -> dict[str, np.ndarray]:
    """Return dict of (N, 6, seam_len, strip_w) float32 border strips.

    All 4 sides are oriented so the physical cut boundary lies at column index
    -1 for 'right'/'bottom' (first piece) and column index 0 for 'left'/'top'
    (second piece), allowing one shared horizontal SeamCNN2D for both H and V.
    """
    n, h, w = images_u8.shape[:3]
    sw_h = max(4, min(strip_w, w))
    sw_v = max(4, min(strip_w, h))

    out: dict[str, np.ndarray] = {
        "right": np.empty((n, 6, seam_len, strip_w), dtype=np.float32),
        "left": np.empty((n, 6, seam_len, strip_w), dtype=np.float32),
        "bottom": np.empty((n, 6, seam_len, strip_w), dtype=np.float32),
        "top": np.empty((n, 6, seam_len, strip_w), dtype=np.float32),
    }

    def _to_6ch(patch_hw3: np.ndarray) -> np.ndarray:
        # patch_hw3: (seam_len, strip_w, 3) float32 in [0, 1]
        raw = patch_hw3 - 0.5
        mu = patch_hw3.mean(axis=(0, 1), keepdims=True)
        sd = patch_hw3.std(axis=(0, 1), keepdims=True) + 1e-3
        znorm = np.clip((patch_hw3 - mu) / sd, -4.0, 4.0) / 4.0
        cat = np.concatenate([raw, znorm], axis=2)  # (seam_len, strip_w, 6)
        return np.transpose(cat, (2, 0, 1))

    for i in range(n):
        im = images_u8[i].astype(np.float32) / 255.0
        # Horizontal: (H, sw_h, 3) -> resize to (strip_w, seam_len) in cv2 (W, H)
        r_p = cv2.resize(im[:, w - sw_h : w, :], (strip_w, seam_len), interpolation=cv2.INTER_AREA)
        l_p = cv2.resize(im[:, :sw_h, :], (strip_w, seam_len), interpolation=cv2.INTER_AREA)
        # Vertical: transpose (sw_v, W, 3) -> (W, sw_v, 3) so seam is along axis 0 and outward is axis 1
        b_p = cv2.resize(np.transpose(im[h - sw_v : h, :, :], (1, 0, 2)), (strip_w, seam_len), interpolation=cv2.INTER_AREA)
        t_p = cv2.resize(np.transpose(im[:sw_v, :, :], (1, 0, 2)), (strip_w, seam_len), interpolation=cv2.INTER_AREA)

        out["right"][i] = _to_6ch(r_p)
        out["left"][i] = _to_6ch(l_p)
        out["bottom"][i] = _to_6ch(b_p)
        out["top"][i] = _to_6ch(t_p)

    return out


class _ResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride=(1, 1), dilation=(1, 1)) -> None:
        super().__init__()
        pad = (dilation[0], dilation[1])
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=pad, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.act = nn.GELU()
        if in_c != out_c or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(h + self.skip(x))


class SeamCNN2D(nn.Module):
    """Dilated 2D ResNet scoring concatenated (B, 6, 64, 40) seam patches."""

    def __init__(self, in_ch: int = 6) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
        )
        self.b1 = _ResBlock(48, 64, stride=(2, 1), dilation=(1, 1))
        self.b2 = _ResBlock(64, 128, stride=(2, 2), dilation=(1, 2))
        self.b3 = _ResBlock(128, 192, stride=(2, 2), dilation=(1, 4))
        self.b4 = _ResBlock(192, 192, stride=(1, 1), dilation=(1, 1))
        self.head = nn.Sequential(
            nn.Linear(192 * 2, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.b1(h)
        h = self.b2(h)
        h = self.b3(h)
        h = self.b4(h)
        avg_p = F.adaptive_avg_pool2d(h, 1).flatten(1)
        max_p = F.adaptive_max_pool2d(h, 1).flatten(1)
        return self.head(torch.cat([avg_p, max_p], dim=1)).squeeze(-1)


@torch.no_grad()
def score_puzzle_seamnet(
    model: SeamCNN2D,
    images_u8: np.ndarray,
    piece_ids: list[int],
    device: str | torch.device = "cpu",
    batch_size: int = 512,
) -> CompatMatrices:
    """Score all N*(N-1) ordered H and V pairs, returning -logit CompatMatrices."""
    model.eval()
    strips = extract_6ch_strips(images_u8)
    n = len(piece_ids)

    def _score_dir(key_a: str, key_b: str) -> np.ndarray:
        A = torch.from_numpy(strips[key_a]).to(device)
        B = torch.from_numpy(strips[key_b]).to(device)
        scores = np.full((n, n), np.inf, dtype=np.float64)
        pairs_i, pairs_j = np.where(~np.eye(n, dtype=bool))
        m = len(pairs_i)
        logits_all = np.empty(m, dtype=np.float32)
        for s in range(0, m, batch_size):
            ii = pairs_i[s : s + batch_size]
            jj = pairs_j[s : s + batch_size]
            patch = torch.cat([A[ii], B[jj]], dim=3)  # (B, 6, 64, 40)
            with torch.amp.autocast("cuda", enabled=(str(device).startswith("cuda"))):
                out = model(patch)
            logits_all[s : s + batch_size] = out.float().cpu().numpy()
        scores[pairs_i, pairs_j] = -logits_all.astype(np.float64)
        return scores

    H = _score_dir("right", "left")
    V = _score_dir("bottom", "top")
    return CompatMatrices(H=H, V=V, piece_ids=list(piece_ids), method="seamnet2d")
