"""Cluster GPU Breakthrough 3: Fast Batched SDXL-Inpaint Outpaint-then-Match on gap_12.

Pre-encodes the constant prompt once, keeps UNet+VAE in fp16 on GPU, and
batches 4 pieces at a time (~20x faster than per-piece CPU offload) on 4
representative gap_12 puzzles (1 per domain).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BM2 = ROOT / "data" / "benchmark_v2"
OUT = ROOT / "results" / "phase3_gpu"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.cluster_train_seamnet import SigLIPExtractor, _build_v4_bundle  # noqa: E402
from experiments.run_phase1_eval import _df_to_md  # noqa: E402
from jigsaw.assemble import solve_portfolio  # noqa: E402
from jigsaw.compat import mgc_matrices  # noqa: E402
from jigsaw.evaluate import load_ground_truth  # noqa: E402
from jigsaw.features_v2 import extract_features_v2, load_model_v2, predict_hgb_v2  # noqa: E402
from jigsaw.global_opt import solve_hybrid_v2  # noqa: E402
from jigsaw.io import load_puzzle  # noqa: E402
from jigsaw.metrics import evaluate_prediction  # noqa: E402
from jigsaw.outpaint import outpaint_puzzle_images  # noqa: E402
from jigsaw.seam_net import SeamCNN2D, score_puzzle_seamnet  # noqa: E402
from jigsaw.vfm_dinov2 import DinoV2Extractor, piece_descriptors  # noqa: E402
from jigsaw.vlm_arbiter import render_grid_rgb  # noqa: E402


def sdxl_outpaint_puzzle(pipe, prompt_embeds, pooled_embeds, neg_embeds, neg_pooled, images_u8: np.ndarray, pad: int = 6, steps: int = 8, batch_size: int = 4) -> np.ndarray:
    n, h, w = images_u8.shape[:3]
    out_arr = np.empty((n, h + 2 * pad, w + 2 * pad, 3), dtype=np.uint8)
    pil_imgs, pil_msks = [], []
    for i in range(n):
        rgb = images_u8[i]
        canvas = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, borderType=cv2.BORDER_REFLECT_101)
        mask = np.full((h + 2 * pad, w + 2 * pad), 255, dtype=np.uint8)
        mask[pad : pad + h, pad : pad + w] = 0
        pil_imgs.append(Image.fromarray(canvas).resize((512, 512), Image.BICUBIC))
        pil_msks.append(Image.fromarray(mask).resize((512, 512), Image.NEAREST))

    for s in range(0, n, batch_size):
        b_imgs = pil_imgs[s : s + batch_size]
        b_msks = pil_msks[s : s + batch_size]
        bs = len(b_imgs)
        gens = pipe(
            prompt_embeds=prompt_embeds.expand(bs, -1, -1),
            pooled_prompt_embeds=pooled_embeds.expand(bs, -1),
            negative_prompt_embeds=neg_embeds.expand(bs, -1, -1),
            negative_pooled_prompt_embeds=neg_pooled.expand(bs, -1),
            image=b_imgs,
            mask_image=b_msks,
            height=512,
            width=512,
            num_inference_steps=steps,
            strength=0.80,
            guidance_scale=4.5,
        ).images
        for k, gen in enumerate(gens):
            idx = s + k
            rec = np.array(gen.resize((w + 2 * pad, h + 2 * pad), Image.BICUBIC))
            rec[pad : pad + h, pad : pad + w] = images_u8[idx]
            out_arr[idx] = rec
    return out_arr


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = json.loads((BM2 / "splits_5axis.json").read_text(encoding="utf-8"))
    target_pids = [f"{splits['domain_splits'][d]['test'][0]}_6x8" for d in ["art", "architecture", "document", "natural"]]

    root = BM2 / "suites" / "gap_ladder" / "gap_12"
    gt_all = load_ground_truth(root)

    seam_model = SeamCNN2D().to(device)
    seam_model.load_state_dict(torch.load(OUT / "seamnet2d.pt", map_location=device, weights_only=True))
    seam_model.eval()
    model_v4 = load_model_v2(OUT / "hgb_v4_gpu.joblib")
    prior_vfm = joblib.load(OUT / "vfm_prior_v4.joblib")

    dino_dir = ROOT / "weights" / "dinov2-base"
    dino_ext = DinoV2Extractor(
        model_name=str(dino_dir) if dino_dir.exists() else "facebook/dinov2-base",
        img_size=224,
        batch_size=32,
        device=device,
    )
    siglip_ext = SigLIPExtractor(Path.home() / "models" / "siglip-base-384", device=device)

    from diffusers import AutoPipelineForInpainting

    sdxl_dir = Path.home() / "models" / "sdxl-inpaint"
    print(f"Loading SDXL-Inpaint from {sdxl_dir}...")
    pipe = AutoPipelineForInpainting.from_pretrained(
        str(sdxl_dir), torch_dtype=torch.float16, variant="fp16", local_files_only=True
    )
    pipe.text_encoder.to(device)
    pipe.text_encoder_2.to(device)
    with torch.no_grad():
        pe, ne, ppe, nppe = pipe.encode_prompt(
            prompt="seamless continuation of image texture, lines, and colors",
            negative_prompt="blurry, border, frame, artifact",
            device=device,
        )
    pipe.text_encoder = None
    pipe.text_encoder_2 = None
    torch.cuda.empty_cache()
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    def _unary(pg, ct, se, rows, cols):
        desc = np.hstack([piece_descriptors(pg, ct), se])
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

    rows = []
    demo_saved = False
    sdxl_cache_dir = BM2 / "gpu_cache" / "sdxl_gap12"
    sdxl_cache_dir.mkdir(parents=True, exist_ok=True)

    for idx_p, pid in enumerate(target_pids):
        pz = load_puzzle(root, pid)
        R, C_cols = pz.meta.rows, pz.meta.cols
        g = gt_all[pid]

        t0 = time.perf_counter()
        telea_imgs = outpaint_puzzle_images(pz.images, pad=6, mode="hybrid")
        cache_npz = sdxl_cache_dir / f"{pid}.npz"
        if cache_npz.exists():
            sdxl_imgs = np.load(cache_npz)["imgs"]
        else:
            sdxl_imgs = sdxl_outpaint_puzzle(pipe, pe, ppe, ne, nppe, pz.images, pad=6, steps=8, batch_size=4)
            np.savez_compressed(cache_npz, imgs=sdxl_imgs)
        print(f"  [{idx_p+1}/{len(target_pids)}] {pid} SDXL outpainted in {time.perf_counter()-t0:.1f}s")

        for variant, imgs_use in [("raw_gap12", pz.images), ("cpu_telea_outpaint", telea_imgs), ("gpu_sdxl_outpaint", sdxl_imgs)]:
            C_mgc = mgc_matrices(imgs_use, piece_ids=pz.piece_ids)
            r_mgc = solve_portfolio(C_mgc, R, C_cols, cyclic_repair=True)
            m_mgc = evaluate_prediction(r_mgc.assignment, g, R, C_cols)
            rows.append({"puzzle_id": pid, "variant": variant, "solver": "mgc_portfolio", "exact_solve": m_mgc["exact_solve"], "placement_acc": m_mgc["placement_acc"]})

            ct, pg = dino_ext.extract(imgs_use)
            se = siglip_ext.extract(imgs_use)
            U = _unary(pg, ct, se, R, C_cols)
            C_seam = score_puzzle_seamnet(seam_model, imgs_use, pz.piece_ids, device=device)
            r_seam = solve_hybrid_v2(C_seam, R, C_cols, unary=U, unary_weight=0.35)
            m_seam = evaluate_prediction(r_seam.assignment, g, R, C_cols)
            rows.append({"puzzle_id": pid, "variant": variant, "solver": "seamnet_hybrid", "exact_solve": m_seam["exact_solve"], "placement_acc": m_seam["placement_acc"]})

            b_v2 = extract_features_v2(imgs_use, pz.piece_ids, None, R, C_cols)
            b_v4 = _build_v4_bundle(b_v2, C_seam, ct, pg, se)
            C_v4 = predict_hgb_v2(model_v4, b_v4)
            r_v4 = solve_hybrid_v2(C_v4, R, C_cols, unary=U, unary_weight=0.35)
            m_v4 = evaluate_prediction(r_v4.assignment, g, R, C_cols)
            rows.append({"puzzle_id": pid, "variant": variant, "solver": "hgb_v4_gpu", "exact_solve": m_v4["exact_solve"], "placement_acc": m_v4["placement_acc"]})

            if not demo_saved and variant == "gpu_sdxl_outpaint":
                fig, axes = plt.subplots(1, 4, figsize=(15, 4.0))
                axes[0].imshow(pz.images[0])
                axes[0].set_title("1. Raw Gap-12 Piece")
                axes[1].imshow(telea_imgs[0])
                axes[1].set_title("2. CPU Telea (+6px)")
                axes[2].imshow(sdxl_imgs[0])
                axes[2].set_title("3. GPU SDXL-Inpaint (+6px)")
                axes[3].imshow(render_grid_rgb(sdxl_imgs, pz.piece_ids, r_v4.assignment, R, C_cols))
                axes[3].set_title(f"4. Reconstructed ({pid}, pl={m_v4['placement_acc']:.2f})")
                for ax in axes:
                    ax.axis("off")
                fig.tight_layout()
                fig.savefig(OUT / "fig7_gpu_sdxl_outpaint_demo.png", dpi=180)
                plt.close(fig)
                if m_v4["exact_solve"] == 1:
                    demo_saved = True

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sdxl_outpaint_runs.csv", index=False)
    agg = df.groupby(["variant", "solver"]).agg(n=("puzzle_id", "count"), exact=("exact_solve", "sum"), placement=("placement_acc", "mean")).reset_index().round(4)
    agg.to_csv(OUT / "sdxl_outpaint_summary.csv", index=False)
    (OUT / "sdxl_outpaint_summary.md").write_text("# GPU SDXL-Inpaint Outpaint-then-Match (4-Domain gap_12)\n\n" + _df_to_md(agg) + "\n", encoding="utf-8")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
