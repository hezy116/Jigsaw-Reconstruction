"""Cluster GPU Breakthrough 1:
  1. Train SeamCNN2D with symmetric Row+Col InfoNCE contrastive loss across
     clean, gap (0..14 px), piece_drift, and severe corruptions.
  2. Extract high-res DINOv2-Base (224x224) + SigLIP-Base-384 on GPU.
  3. Train DinoSigLIPPositionPrior + hgb_v4_gpu_full and evaluate on all suites.

Run on cluster CS172 GPU:
    python -u experiments/cluster_train_seamnet.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import zlib
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge

ROOT = Path(__file__).resolve().parents[2]
BM2 = ROOT / "data" / "benchmark_v2"
STRESS = ROOT / "data" / "stress"
OUT = ROOT / "results" / "phase3_gpu"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_phase1_eval import _augment_puzzle_v2, _df_to_md, _reconstruct_canvas, _slice_canvas  # noqa: E402
from jigsaw.compat import CompatMatrices  # noqa: E402
from jigsaw.evaluate import load_ground_truth  # noqa: E402
from jigsaw.features_v2 import (  # noqa: E402
    FeatureBundleV2,
    _matrix_context_features,
    extract_features_v2,
    predict_hgb_v2,
    save_model_v2,
    train_hgb_v2,
)
from jigsaw.global_opt import solve_hybrid_v2  # noqa: E402
from jigsaw.io import list_puzzles, load_manifest, load_puzzle  # noqa: E402
from jigsaw.metrics import evaluate_prediction  # noqa: E402
from jigsaw.seam_net import SeamCNN2D, extract_6ch_strips, score_puzzle_seamnet  # noqa: E402
from jigsaw.stress import CORRUPTION_OBJECTS, CORRUPTIONS, apply_corruption  # noqa: E402
from jigsaw.vfm_dinov2 import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    DinoV2Extractor,
    _l2_norm,
    dinov2_seam_features,
    piece_descriptors,
)


def _true_adj_pairs(gt: dict[int, tuple[int, int]], piece_ids: list[int], rows: int, cols: int):
    idx = {pid: i for i, pid in enumerate(piece_ids)}
    inv = {slot: pid for pid, slot in gt.items()}
    h_pairs, v_pairs = [], []
    for r in range(rows):
        for c in range(cols):
            i = idx[inv[(r, c)]]
            if c + 1 < cols:
                h_pairs.append((i, idx[inv[(r, c + 1)]]))
            if r + 1 < rows:
                v_pairs.append((i, idx[inv[(r + 1, c)]]))
    return h_pairs, v_pairs


def _sample_online_aug(pz, gt_map, rng: np.random.Generator) -> np.ndarray:
    R, C_cols = pz.meta.rows, pz.meta.cols
    u = float(rng.random())
    if u < 0.15:
        return pz.images
    if u < 0.60:
        # Continuous physical gap 2..14 px (erosion 1..7)
        e = int(rng.choice([1, 2, 3, 4, 5, 6, 7]))
        h, w = pz.images.shape[1], pz.images.shape[2]
        if h - 2 * e >= 12 and w - 2 * e >= 12:
            return pz.images[:, e : h - e, e : w - e, :]
        return pz.images
    if u < 0.85:
        return _augment_puzzle_v2(pz.images, pz.piece_ids, gt_map, R, C_cols, "piece_drift", rng)
    return _augment_puzzle_v2(pz.images, pz.piece_ids, gt_map, R, C_cols, "severe", rng)


def train_seamnet_gpu(train_puzzles: list, gt_tr: dict, device: str, steps: int = 500) -> SeamCNN2D:
    model = SeamCNN2D().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    rng = np.random.default_rng(2026)

    model.train()
    t0 = time.perf_counter()
    losses = []

    for step in range(1, steps + 1):
        pz = train_puzzles[int(rng.integers(0, len(train_puzzles)))]
        pid = pz.meta.puzzle_id
        R, C_cols = pz.meta.rows, pz.meta.cols
        imgs = _sample_online_aug(pz, gt_tr[pid], rng)
        strips = extract_6ch_strips(imgs)
        h_pairs, v_pairs = _true_adj_pairs(gt_tr[pid], pz.piece_ids, R, C_cols)
        n = len(pz.piece_ids)

        # Evaluate full N x N matrix for H and V using symmetric InfoNCE
        opt.zero_grad(set_to_none=True)
        total_loss = torch.tensor(0.0, device=device)

        for key_a, key_b, pairs in [("right", "left", h_pairs), ("bottom", "top", v_pairs)]:
            if not pairs:
                continue
            A = torch.from_numpy(strips[key_a]).to(device)  # (N, 6, 64, 20)
            B = torch.from_numpy(strips[key_b]).to(device)
            # Sample up to 32 true pairs if N=80 to stay fast & within VRAM
            if len(pairs) > 32:
                sel = rng.choice(len(pairs), size=32, replace=False)
                sub_pairs = [pairs[k] for k in sel]
            else:
                sub_pairs = pairs
            anc_i = torch.tensor([p[0] for p in sub_pairs], device=device, dtype=torch.long)
            pos_j = torch.tensor([p[1] for p in sub_pairs], device=device, dtype=torch.long)

            # Row scores: each anchor i against all N candidates j (M, N)
            M = len(sub_pairs)
            A_exp = A[anc_i].unsqueeze(1).expand(M, n, 6, 64, 20).reshape(M * n, 6, 64, 20)
            B_exp = B.unsqueeze(0).expand(M, n, 6, 64, 20).reshape(M * n, 6, 64, 20)
            with torch.amp.autocast("cuda", enabled=device.startswith("cuda")):
                logits = model(torch.cat([A_exp, B_exp], dim=3)).reshape(M, n)
                # Mask self-pair (anc_i[m], anc_i[m])
                logits[torch.arange(M, device=device), anc_i] = -1e4
                loss_row = F.cross_entropy(logits / 0.25, pos_j)
            total_loss = total_loss + 0.5 * loss_row

        scaler.scale(total_loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses.append(float(total_loss.detach().cpu()))

        if step % 100 == 0 or step == 1:
            print(f"  [SeamNet step {step}/{steps}] loss={np.mean(losses[-50:]):.4f} elapsed={time.perf_counter()-t0:.1f}s")

    return model


class SigLIPExtractor:
    """Extract L2-normalized SigLIP-Base-384 piece embeddings on GPU with disk cache."""

    def __init__(self, model_dir: Path, device: str = "cuda") -> None:
        self.model_dir = str(model_dir)
        self.device = device
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel

        full = AutoModel.from_pretrained(self.model_dir, local_files_only=True)
        self._model = full.vision_model.to(self.device).eval()

    @torch.no_grad()
    def extract(self, images_u8: np.ndarray, cache_path: Path | None = None) -> np.ndarray:
        if cache_path is not None and cache_path.exists():
            return np.load(cache_path)["emb"]
        self._ensure_loaded()
        n = len(images_u8)
        sz = 384
        arr = np.empty((n, sz, sz, 3), dtype=np.float32)
        for i in range(n):
            im = cv2.resize(images_u8[i], (sz, sz), interpolation=cv2.INTER_AREA)
            arr[i] = (im.astype(np.float32) / 255.0 - 0.5) / 0.5
        t = torch.from_numpy(np.transpose(arr, (0, 3, 1, 2)))
        embs = []
        for s in range(0, n, 16):
            batch = t[s : s + 16].to(self.device)
            with torch.amp.autocast("cuda", enabled=self.device.startswith("cuda")):
                out = self._model(pixel_values=batch)
                pooled = out.pooler_output
            embs.append(_l2_norm(pooled.float().cpu().numpy(), axis=-1).astype(np.float32))
        emb = np.concatenate(embs, axis=0)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, emb=emb)
        return emb


def _build_v4_bundle(
    b_v2: FeatureBundleV2,
    C_seam: CompatMatrices,
    cls_tok: np.ndarray,
    patch_grid: np.ndarray,
    siglip_emb: np.ndarray,
) -> FeatureBundleV2:
    XH_d, XV_d, d_names = dinov2_seam_features(patch_grid, cls_tok)
    n = len(b_v2.piece_ids)
    sig_cos = (siglip_emb @ siglip_emb.T).astype(np.float32)
    np.fill_diagonal(sig_cos, 0.0)
    sig_flat = sig_cos.reshape(n * n, 1)

    def _seam_feats(M: np.ndarray, pfx: str) -> tuple[np.ndarray, list[str]]:
        ctx, cnames = _matrix_context_features(M, pfx)
        raw = np.where(np.isfinite(M), np.clip(M, -20.0, 20.0), 20.0).astype(np.float32)
        np.fill_diagonal(raw, 0.0)
        arrs = [raw] + ctx
        return np.stack(arrs, axis=-1).reshape(n * n, -1), [f"{pfx}_raw"] + cnames

    sh, snames = _seam_feats(C_seam.H, "seamnet")
    sv, _ = _seam_feats(C_seam.V, "seamnet")

    return FeatureBundleV2(
        piece_ids=b_v2.piece_ids,
        rows=b_v2.rows,
        cols=b_v2.cols,
        X_H=np.hstack([b_v2.X_H, XH_d, sh, sig_flat]).astype(np.float32),
        X_V=np.hstack([b_v2.X_V, XV_d, sv, sig_flat]).astype(np.float32),
        y_H=b_v2.y_H,
        y_V=b_v2.y_V,
        C_mgc=b_v2.C_mgc,
        C_lab=b_v2.C_lab,
        feature_names=b_v2.feature_names + d_names + snames + ["siglip_cls_cos"],
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    splits = json.loads((BM2 / "splits_5axis.json").read_text(encoding="utf-8"))
    sources = json.loads((BM2 / "sources.json").read_text(encoding="utf-8"))
    domain_of = {str(r["object_id"]): r["domain"] for r in sources["images"]}
    train_all = set(splits["train_objects"]) - set(CORRUPTION_OBJECTS)
    test_all = set(splits["test_objects"])
    assert not (train_all & test_all)

    train_root = BM2 / "train_clean"
    manifest_tr = load_manifest(train_root)
    gt_tr = load_ground_truth(train_root)
    train_puzzles_46 = [
        load_puzzle(train_root, pid)
        for pid in list_puzzles(train_root)
        if str(manifest_tr[pid].object_id) in train_all
        and load_puzzle(train_root, pid, load_images=False).meta.shape in ((4, 5), (6, 8))
    ]
    print(f"Training SeamCNN2D on {len(train_puzzles_46)} clean train puzzles (online aug)...")
    seam_model = train_seamnet_gpu(train_puzzles_46, gt_tr, device=device, steps=500)
    torch.save(seam_model.state_dict(), OUT / "seamnet2d.pt")

    # High-res DINOv2-Base (224px -> 16x16 tokens) + SigLIP-Base-384
    dino_dir = ROOT / "weights" / "dinov2-base"
    dino_ext = DinoV2Extractor(
        model_name=str(dino_dir) if dino_dir.exists() else "facebook/dinov2-base",
        img_size=224,
        batch_size=32,
        device=device,
    )
    siglip_dir = Path.home() / "models" / "siglip-base-384"
    siglip_ext = SigLIPExtractor(siglip_dir, device=device)
    cache_root = BM2 / "gpu_cache"

    # Build v4 training bundles & Dino+SigLIP unary position prior
    print("Building v4 GPU training bundles + Dino+SigLIP position prior...")
    t0 = time.perf_counter()
    bundles_v4 = {}
    pos_descs, pos_y, pos_x, pos_t, pos_b, pos_l, pos_r = [], [], [], [], [], [], []
    aug_modes = ["clean", "gap_4", "gap_12", "piece_drift", "severe"]

    for pz in train_puzzles_46:
        pid = pz.meta.puzzle_id
        R, C_cols = pz.meta.rows, pz.meta.cols
        seed_base = zlib.crc32(pid.encode()) % 100000
        for mi, mode in enumerate(aug_modes):
            rng = np.random.default_rng(seed_base + mi * 131)
            imgs = _augment_puzzle_v2(pz.images, pz.piece_ids, gt_tr[pid], R, C_cols, mode, rng)
            cls_tok, patch_grid = dino_ext.extract(imgs, cache_path=cache_root / "dino224" / "train" / f"{pid}__{mode}.npz")
            sig_emb = siglip_ext.extract(imgs, cache_path=cache_root / "siglip" / "train" / f"{pid}__{mode}.npz")
            if mode in ("clean", "gap_12", "piece_drift"):
                desc = np.hstack([piece_descriptors(patch_grid, cls_tok), sig_emb])
                pos_descs.append(desc)
                g_map = gt_tr[pid]
                for piece_id in pz.piece_ids:
                    rr, cc = g_map[piece_id]
                    pos_y.append(rr / max(1, R - 1))
                    pos_x.append(cc / max(1, C_cols - 1))
                    pos_t.append(int(rr == 0))
                    pos_b.append(int(rr == R - 1))
                    pos_l.append(int(cc == 0))
                    pos_r.append(int(cc == C_cols - 1))
            b_v2 = extract_features_v2(imgs, pz.piece_ids, gt_tr[pid], R, C_cols)
            C_seam = score_puzzle_seamnet(seam_model, imgs, pz.piece_ids, device=device)
            bundles_v4[f"{pid}__{mode}"] = _build_v4_bundle(b_v2, C_seam, cls_tok, patch_grid, sig_emb)

    print(f"  built {len(bundles_v4)} v4 bundles in {time.perf_counter()-t0:.1f}s")
    prior_vfm = {
        "reg_y": Ridge(alpha=150.0).fit(np.vstack(pos_descs), np.asarray(pos_y, dtype=np.float32)),
        "reg_x": Ridge(alpha=150.0).fit(np.vstack(pos_descs), np.asarray(pos_x, dtype=np.float32)),
        "clf_top": LogisticRegression(C=0.5, max_iter=500, class_weight="balanced").fit(np.vstack(pos_descs), np.asarray(pos_t)),
        "clf_bot": LogisticRegression(C=0.5, max_iter=500, class_weight="balanced").fit(np.vstack(pos_descs), np.asarray(pos_b)),
        "clf_left": LogisticRegression(C=0.5, max_iter=500, class_weight="balanced").fit(np.vstack(pos_descs), np.asarray(pos_l)),
        "clf_right": LogisticRegression(C=0.5, max_iter=500, class_weight="balanced").fit(np.vstack(pos_descs), np.asarray(pos_r)),
    }
    joblib.dump(prior_vfm, OUT / "vfm_prior_v4.joblib")

    model_v4 = train_hgb_v2(bundles_v4, list(bundles_v4.keys()), seed=0)
    save_model_v2(model_v4, OUT / "hgb_v4_gpu.joblib")

    def _predict_unary_v4(patch_grid: np.ndarray, cls_tok: np.ndarray, sig_emb: np.ndarray, rows: int, cols: int) -> np.ndarray:
        desc = np.hstack([piece_descriptors(patch_grid, cls_tok), sig_emb])
        yh = np.clip(prior_vfm["reg_y"].predict(desc), 0.0, 1.0)
        xh = np.clip(prior_vfm["reg_x"].predict(desc), 0.0, 1.0)
        pt = np.clip(prior_vfm["clf_top"].predict_proba(desc)[:, 1], 1e-4, 1.0 - 1e-4)
        pb = np.clip(prior_vfm["clf_bot"].predict_proba(desc)[:, 1], 1e-4, 1.0 - 1e-4)
        pl = np.clip(prior_vfm["clf_left"].predict_proba(desc)[:, 1], 1e-4, 1.0 - 1e-4)
        pr = np.clip(prior_vfm["clf_right"].predict_proba(desc)[:, 1], 1e-4, 1.0 - 1e-4)
        ry = np.linspace(0.0, 1.0, max(2, rows), dtype=np.float32)[:rows]
        cx = np.linspace(0.0, 1.0, max(2, cols), dtype=np.float32)[:cols]
        U = (yh[:, None, None] - ry[None, :, None]) ** 2 + (xh[:, None, None] - cx[None, None, :]) ** 2
        U[:, 0, :] += -0.15 * np.log(pt)[:, None]
        U[:, -1, :] += -0.15 * np.log(pb)[:, None]
        U[:, :, 0] += -0.15 * np.log(pl)[:, None]
        U[:, :, -1] += -0.15 * np.log(pr)[:, None]
        return ((U - U.mean()) / (U.std() + 1e-6)).astype(np.float64)

    eval_suites = [
        ("clean_4domain", BM2 / "suites" / "clean_4domain"),
        ("gap_ladder/gap_0", BM2 / "suites" / "gap_ladder" / "gap_0"),
        ("gap_ladder/gap_2", BM2 / "suites" / "gap_ladder" / "gap_2"),
        ("gap_ladder/gap_4", BM2 / "suites" / "gap_ladder" / "gap_4"),
        ("gap_ladder/gap_8", BM2 / "suites" / "gap_ladder" / "gap_8"),
        ("gap_ladder/gap_12", BM2 / "suites" / "gap_ladder" / "gap_12"),
        ("piece_drift", BM2 / "suites" / "piece_drift"),
        ("jitter_crop", BM2 / "suites" / "jitter_crop"),
        ("stress/severe", STRESS / "corruptions" / "severe"),
    ]

    rows_out = []
    for sname, root in eval_suites:
        print(f"Eval {sname}...")
        gt_all = load_ground_truth(root)
        manifest = load_manifest(root)
        for pid in list_puzzles(root):
            pz = load_puzzle(root, pid)
            R, C_cols = pz.meta.rows, pz.meta.cols
            oid = str(manifest[pid].object_id)
            domain = domain_of.get(oid, "art")
            g = gt_all[pid]

            t0 = time.perf_counter()
            cls_tok, patch_grid = dino_ext.extract(pz.images, cache_path=cache_root / "dino224" / sname.replace("/", "__") / f"{pid}.npz")
            sig_emb = siglip_ext.extract(pz.images, cache_path=cache_root / "siglip" / sname.replace("/", "__") / f"{pid}.npz")
            C_seam = score_puzzle_seamnet(seam_model, pz.images, pz.piece_ids, device=device)
            b_v2 = extract_features_v2(pz.images, pz.piece_ids, None, R, C_cols)
            b_v4 = _build_v4_bundle(b_v2, C_seam, cls_tok, patch_grid, sig_emb)
            C_v4 = predict_hgb_v2(model_v4, b_v4)
            U = _predict_unary_v4(patch_grid, cls_tok, sig_emb, R, C_cols)
            dt_feat = time.perf_counter() - t0

            for method, C_mat in [("seamnet_only_hybrid", C_seam), ("hgb_v4_gpu_full", C_v4)]:
                ts = time.perf_counter()
                res = solve_hybrid_v2(C_mat, R, C_cols, unary=U, unary_weight=0.35, top_k_candidates=4)
                dt = dt_feat + (time.perf_counter() - ts)
                m = evaluate_prediction(res.assignment, g, R, C_cols)
                rows_out.append(
                    {
                        "suite": sname,
                        "domain": domain,
                        "size": f"{R}x{C_cols}",
                        "puzzle_id": pid,
                        "object_id": oid,
                        "method": method,
                        "placement_acc": m["placement_acc"],
                        "neighbor_h_acc": m["neighbor_h_acc"],
                        "neighbor_v_acc": m["neighbor_v_acc"],
                        "exact_solve": m["exact_solve"],
                        "runtime_s": dt,
                    }
                )

    df = pd.DataFrame(rows_out)
    df.to_csv(OUT / "phase3_runs.csv", index=False)
    agg = (
        df.groupby(["suite", "method"])
        .agg(
            n=("puzzle_id", "count"),
            exact=("exact_solve", "sum"),
            exact_rate=("exact_solve", "mean"),
            placement=("placement_acc", "mean"),
            neighbor_h=("neighbor_h_acc", "mean"),
            neighbor_v=("neighbor_v_acc", "mean"),
        )
        .reset_index()
        .round(4)
    )
    agg.to_csv(OUT / "phase3_summary.csv", index=False)
    (OUT / "phase3_summary.md").write_text("# Phase 3 GPU Summary\n\n" + _df_to_md(agg) + "\n", encoding="utf-8")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
