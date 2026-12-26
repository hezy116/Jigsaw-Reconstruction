"""Offline unit tests for SeamNet-2D (Phase 3 GPU module)."""

import numpy as np
import torch

from jigsaw.seam_net import SeamCNN2D, extract_6ch_strips, score_puzzle_seamnet


def test_seam_net_forward_and_scoring():
    rng = np.random.default_rng(77)
    imgs = rng.integers(0, 255, size=(6, 36, 40, 3), dtype=np.uint8)
    strips = extract_6ch_strips(imgs)
    assert strips["right"].shape == (6, 6, 64, 20)
    assert strips["bottom"].shape == (6, 6, 64, 20)

    model = SeamCNN2D()
    x = torch.zeros((4, 6, 64, 40), dtype=torch.float32)
    y = model(x)
    assert y.shape == (4,)

    C = score_puzzle_seamnet(model, imgs, piece_ids=list(range(1, 7)), device="cpu", batch_size=16)
    assert C.H.shape == (6, 6) and C.V.shape == (6, 6)
    assert np.isinf(np.diag(C.H)).all()
    assert np.isfinite(C.H[~np.eye(6, dtype=bool)]).all()
