"""Optional Cluster GPU Script: Stable Diffusion Inpainting Outpaint-then-Match.

Designed for CS172 GPU partition via slurm_cs172_outpaint.sh.
Extends each gapped puzzle piece outward by `pad` pixels using a diffusion
inpainting pipeline, then saves outpainted puzzles for the fast jigsaw solver.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--pad", type=int, default=6)
    ap.add_argument("--model-id", default="runwayml/stable-diffusion-inpainting")
    args = ap.parse_args()

    from diffusers import StableDiffusionInpaintPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        args.model_id, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)

    src = Path(args.suite_root) / "puzzles"
    dst = Path(args.out_root) / "puzzles"
    for pdir in sorted(src.iterdir()):
        if not pdir.is_dir():
            continue
        out_pieces = dst / pdir.name / "pieces"
        out_pieces.mkdir(parents=True, exist_ok=True)
        for f in sorted((pdir / "pieces").glob("*.png")):
            bgr = cv2.imread(str(f), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            pad = args.pad
            canvas = np.zeros((h + 2 * pad, w + 2 * pad, 3), dtype=np.uint8)
            canvas[pad : pad + h, pad : pad + w] = rgb
            mask = np.full((h + 2 * pad, w + 2 * pad), 255, dtype=np.uint8)
            mask[pad : pad + h, pad : pad + w] = 0

            pil_img = Image.fromarray(canvas).resize((512, 512), Image.BICUBIC)
            pil_msk = Image.fromarray(mask).resize((512, 512), Image.NEAREST)
            out_pil = pipe(prompt="seamless continuation of artwork texture and lines", image=pil_img, mask_image=pil_msk, num_inference_steps=20).images[0]
            out_arr = np.array(out_pil.resize((w + 2 * pad, h + 2 * pad), Image.BICUBIC))
            out_arr[pad : pad + h, pad : pad + w] = rgb
            cv2.imwrite(str(out_pieces / f.name), cv2.cvtColor(out_arr, cv2.COLOR_RGB2BGR))
        print("outpainted", pdir.name)


if __name__ == "__main__":
    main()
