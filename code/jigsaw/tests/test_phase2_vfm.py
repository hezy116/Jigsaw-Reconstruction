"""Offline unit tests for Step 4 (DINOv2 features), Step 5 (VLM arbiter), Step 6 (outpaint)."""

import numpy as np

from jigsaw.outpaint import outpaint_piece, outpaint_puzzle_images
from jigsaw.vfm_dinov2 import DinoPositionPrior, dinov2_seam_features, piece_descriptors
from jigsaw.vlm_arbiter import parse_vlm_json, render_candidate_sheet


def test_dinov2_seam_features_and_position_prior_offline():
    rng = np.random.default_rng(123)
    n, g, d = 12, 8, 384
    patch = rng.normal(0, 1, size=(n, g, g, d)).astype(np.float32)
    patch /= np.linalg.norm(patch, axis=-1, keepdims=True)
    cls_tok = rng.normal(0, 1, size=(n, d)).astype(np.float32)
    cls_tok /= np.linalg.norm(cls_tok, axis=-1, keepdims=True)

    # Make piece 0's right column identical to piece 1's left column
    patch[1, :, 0, :] = patch[0, :, -1, :]

    XH, XV, names = dinov2_seam_features(patch, cls_tok)
    assert XH.shape == (n * n, len(names))
    assert XV.shape == (n * n, len(names))
    assert np.all(np.isfinite(XH))
    assert np.all(np.isfinite(XV))
    # dino_cos_mean is index 0 -> pair (0, 1) should have cosine ~ 1.0
    assert XH.reshape(n, n, -1)[0, 1, 0] > 0.99

    desc = piece_descriptors(patch, cls_tok)
    assert desc.shape == (n, 5 * d)
    prior = DinoPositionPrior.fit(
        desc,
        norm_y=rng.uniform(0, 1, n),
        norm_x=rng.uniform(0, 1, n),
        is_top=np.array([1, 1, 0, 0] * 3),
        is_bot=np.array([0, 0, 1, 1] * 3),
        is_left=np.array([1, 0, 1, 0] * 3),
        is_right=np.array([0, 1, 0, 1] * 3),
    )
    U = prior.predict_unary(patch, cls_tok, 3, 4)
    assert U.shape == (n, 3, 4)
    assert np.all(np.isfinite(U))


def test_outpaint_piece_preserves_center_and_shapes():
    rng = np.random.default_rng(9)
    imgs = rng.integers(0, 255, size=(5, 24, 24, 3), dtype=np.uint8)
    out = outpaint_puzzle_images(imgs, pad=4, mode="hybrid")
    assert out.shape == (5, 32, 32, 3)
    assert np.array_equal(out[:, 4:-4, 4:-4, :], imgs)
    single = outpaint_piece(imgs[0], pad=6, mode="telea")
    assert single.shape == (36, 36, 3)
    assert np.array_equal(single[6:-6, 6:-6, :], imgs[0])


def test_vlm_render_sheet_and_json_parser():
    rng = np.random.default_rng(5)
    imgs = rng.integers(0, 255, size=(6, 32, 32, 3), dtype=np.uint8)
    pids = list(range(1, 7))
    cand0 = {pid: (r, c) for pid, (r, c) in zip(pids, [(r, c) for r in range(2) for c in range(3)])}
    cand1 = {pid: ((r + 1) % 2, c) for pid, (r, c) in cand0.items()}
    sheet = render_candidate_sheet(imgs, pids, [cand0, cand1], 2, 3, panel_max_side=160)
    assert sheet.ndim == 3 and sheet.shape[2] == 3

    raw_resp = '```json\n{"best_label": "B", "cyclic_shift_issue": "vertical", "bad_seams": [[0, 1, "right"]], "reason": "better alignment"}\n```'
    parsed = parse_vlm_json(raw_resp, n_cands=2)
    assert parsed["best_label"] == "B"
    assert parsed["bad_seams"] == [(0, 1, "right")]
