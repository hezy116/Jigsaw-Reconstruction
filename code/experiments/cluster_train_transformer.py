"""Cluster GPU Breakthrough 2: End-to-End Graph Transformer + Sinkhorn Permutation Baseline.

Trains a 4-layer Transformer Encoder on frozen DINOv2-Base piece descriptors +
learned border strip projections to directly predict (N, 48) slot assignments
on 6x8 puzzles via differentiable Log-Sinkhorn, evaluated with Hungarian rounding.

Run on cluster CS172 GPU (after cluster_train_seamnet.py populates dino224 cache):
    python -u experiments/cluster_train_transformer.py
"""

from __future__ import annotations

import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
BM2 = ROOT / "data" / "benchmark_v2"
OUT = ROOT / "results" / "phase3_gpu"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_phase1_eval import _augment_puzzle_v2, _df_to_md  # noqa: E402
from jigsaw.evaluate import load_ground_truth  # noqa: E402
from jigsaw.io import list_puzzles, load_manifest, load_puzzle  # noqa: E402
from jigsaw.metrics import evaluate_prediction  # noqa: E402
from jigsaw.stress import CORRUPTION_OBJECTS  # noqa: E402
from jigsaw.vfm_dinov2 import DinoV2Extractor, piece_descriptors  # noqa: E402


def log_sinkhorn(log_alpha: torch.Tensor, n_iters: int = 12) -> torch.Tensor:
    for _ in range(n_iters):
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-2, keepdim=True)
    return log_alpha


class JigsawTransformer(nn.Module):
    def __init__(self, in_dim: int = 3840, d_model: int = 512, n_slots: int = 48) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=1024, dropout=0.1, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=4)
        self.head = nn.Linear(d_model, n_slots)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, in_dim) -> (B, N, N) assignment logits
        h = self.encoder(self.proj(x))
        return self.head(h)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = json.loads((BM2 / "splits_5axis.json").read_text(encoding="utf-8"))
    train_all = set(splits["train_objects"]) - set(CORRUPTION_OBJECTS)

    dino_dir = ROOT / "weights" / "dinov2-base"
    dino_ext = DinoV2Extractor(
        model_name=str(dino_dir) if dino_dir.exists() else "facebook/dinov2-base",
        img_size=224,
        batch_size=32,
        device=device,
    )
    cache_root = BM2 / "gpu_cache" / "dino224"

    train_root = BM2 / "train_clean"
    manifest_tr = load_manifest(train_root)
    gt_tr = load_ground_truth(train_root)

    train_items = []
    for pid in list_puzzles(train_root):
        if str(manifest_tr[pid].object_id) not in train_all:
            continue
        pz = load_puzzle(train_root, pid, load_images=False)
        if pz.meta.shape != (6, 8):
            continue
        pz = load_puzzle(train_root, pid)
        g_map = gt_tr[pid]
        targets = np.array([g_map[p][0] * 8 + g_map[p][1] for p in pz.piece_ids], dtype=np.int64)
        seed_base = zlib.crc32(pid.encode()) % 100000
        for mi, mode in enumerate(["clean", "gap_4", "gap_12", "piece_drift", "severe"]):
            rng = np.random.default_rng(seed_base + mi * 131)
            imgs = _augment_puzzle_v2(pz.images, pz.piece_ids, g_map, 6, 8, mode, rng)
            cls_tok, patch_grid = dino_ext.extract(imgs, cache_path=cache_root / "train" / f"{pid}__{mode}.npz")
            desc = piece_descriptors(patch_grid, cls_tok)  # (48, 3840)
            train_items.append((desc, targets))

    print(f"Training JigsawTransformer on {len(train_items)} 6x8 cached puzzles...")
    model = JigsawTransformer(in_dim=train_items[0][0].shape[1], d_model=512, n_slots=48).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    epochs = 25
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(42)

    model.train()
    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(train_items))
        ep_loss = []
        for idx in range(0, len(perm), 8):
            batch_ids = perm[idx : idx + 8]
            xs = torch.from_numpy(np.stack([train_items[k][0] for k in batch_ids])).to(device)
            ys = torch.from_numpy(np.stack([train_items[k][1] for k in batch_ids])).to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xs)
            log_p = log_sinkhorn(logits, n_iters=10)
            loss = F.nll_loss(log_p.reshape(-1, 48), ys.reshape(-1))
            loss.backward()
            opt.step()
            ep_loss.append(float(loss.detach().cpu()))
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"  [Transformer epoch {ep}/{epochs}] loss={np.mean(ep_loss):.4f}")

    torch.save(model.state_dict(), OUT / "transformer_sinkhorn.pt")
    model.eval()

    eval_suites = [
        ("clean_4domain", BM2 / "suites" / "clean_4domain"),
        ("gap_ladder/gap_4", BM2 / "suites" / "gap_ladder" / "gap_4"),
        ("gap_ladder/gap_8", BM2 / "suites" / "gap_ladder" / "gap_8"),
        ("gap_ladder/gap_12", BM2 / "suites" / "gap_ladder" / "gap_12"),
        ("piece_drift", BM2 / "suites" / "piece_drift"),
    ]

    rows_out = []
    for sname, root in eval_suites:
        gt_all = load_ground_truth(root)
        for pid in list_puzzles(root):
            pz = load_puzzle(root, pid, load_images=False)
            if pz.meta.shape != (6, 8):
                continue
            pz = load_puzzle(root, pid)
            cls_tok, patch_grid = dino_ext.extract(pz.images, cache_path=cache_root / sname.replace("/", "__") / f"{pid}.npz")
            desc = piece_descriptors(patch_grid, cls_tok)
            t0 = time.perf_counter()
            with torch.no_grad():
                logits = model(torch.from_numpy(desc[None, ...]).to(device))[0].cpu().numpy()
            rr, cc = linear_sum_assignment(-logits)
            assign = {pz.piece_ids[int(i)]: (int(s // 8), int(s % 8)) for i, s in zip(rr, cc)}
            dt = time.perf_counter() - t0
            m = evaluate_prediction(assign, gt_all[pid], 6, 8)
            rows_out.append(
                {
                    "suite": sname,
                    "method": "transformer_sinkhorn",
                    "puzzle_id": pid,
                    "exact_solve": m["exact_solve"],
                    "placement_acc": m["placement_acc"],
                    "neighbor_h_acc": m["neighbor_h_acc"],
                    "neighbor_v_acc": m["neighbor_v_acc"],
                    "runtime_s": dt,
                }
            )

    df = pd.DataFrame(rows_out)
    df.to_csv(OUT / "transformer_runs.csv", index=False)
    agg = df.groupby("suite").agg(n=("puzzle_id", "count"), exact=("exact_solve", "sum"), placement=("placement_acc", "mean")).reset_index().round(4)
    agg.to_csv(OUT / "transformer_summary.csv", index=False)
    (OUT / "transformer_summary.md").write_text("# End-to-End Transformer + Sinkhorn (6x8)\n\n" + _df_to_md(agg) + "\n", encoding="utf-8")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
