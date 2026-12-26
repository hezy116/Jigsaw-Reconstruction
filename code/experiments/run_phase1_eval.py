"""Phase 1 v2 training and comprehensive evaluation across:
  1. original69 (mgc_portfolio_v2, irls_lp)
  2. stress/corruptions/severe (24 puzzles)
  3. benchmark_v2 suites:
     - clean_4domain (72 puzzles, 4 domains)
     - gap_ladder/gap_{0,2,4,8,12} (120 puzzles)
     - piece_drift (24 puzzles)
     - shred_strip (32 puzzles)
     - jitter_crop (16 puzzles)
     - cross-domain art -> {architecture, document, natural}

Run from jigsaw-project/code:
    python experiments/run_phase1_eval.py
"""

from __future__ import annotations

import json
import sys
import time
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
BM2 = ROOT / "data" / "benchmark_v2"
STRESS = ROOT / "data" / "stress"
OUT = ROOT / "results" / "phase1_v2"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jigsaw.assemble import assemble, solve_portfolio  # noqa: E402
from jigsaw.compat import mgc_matrices  # noqa: E402
from jigsaw.evaluate import load_ground_truth  # noqa: E402
from jigsaw.features_v2 import (  # noqa: E402
    extract_features_v2,
    predict_hgb_v2,
    save_model_v2,
    train_hgb_v2,
)
from jigsaw.global_opt import solve_hybrid_v2, solve_irls_lp  # noqa: E402
from jigsaw.io import DEFAULT_DATA_ROOT, list_puzzles, load_manifest, load_puzzle  # noqa: E402
from jigsaw.learned import extract_features as extract_features_v1  # noqa: E402
from jigsaw.learned import fuse as fuse_v1, load_model as load_model_v1, predict_bundle as predict_v1  # noqa: E402
from jigsaw.metrics import evaluate_prediction  # noqa: E402
from jigsaw.stress import CORRUPTION_OBJECTS, CORRUPTIONS, apply_corruption  # noqa: E402

AUG_MODES = ["clean", "gap_2", "gap_4", "gap_8", "piece_drift", "severe"]


def _reconstruct_canvas(images: np.ndarray, piece_ids: list[int], gt: dict[int, tuple[int, int]], rows: int, cols: int) -> np.ndarray:
    ph, pw = images.shape[1], images.shape[2]
    canvas = np.zeros((rows * ph, cols * pw, 3), dtype=images.dtype)
    idx = {pid: i for i, pid in enumerate(piece_ids)}
    for pid, (r, c) in gt.items():
        canvas[r * ph : (r + 1) * ph, c * pw : (c + 1) * pw] = images[idx[pid]]
    return canvas


def _slice_canvas(canvas: np.ndarray, piece_ids: list[int], gt: dict[int, tuple[int, int]], rows: int, cols: int, erosion: int = 0) -> np.ndarray:
    ph, pw = canvas.shape[0] // rows, canvas.shape[1] // cols
    idx = {pid: i for i, pid in enumerate(piece_ids)}
    out = np.empty((len(piece_ids), ph - 2 * erosion, pw - 2 * erosion, 3), dtype=canvas.dtype)
    for pid, (r, c) in gt.items():
        tile = canvas[r * ph : (r + 1) * ph, c * pw : (c + 1) * pw]
        if erosion > 0:
            tile = tile[erosion : ph - erosion, erosion : pw - erosion]
        out[idx[pid]] = tile
    return out


def _augment_puzzle_v2(images: np.ndarray, piece_ids: list[int], gt: dict[int, tuple[int, int]], rows: int, cols: int, mode: str, rng: np.random.Generator) -> np.ndarray:
    if mode == "clean":
        return images
    if mode.startswith("gap_"):
        gap_px = int(mode.split("_")[1])
        erosion = gap_px // 2
        return images[:, erosion : images.shape[1] - erosion, erosion : images.shape[2] - erosion, :]
    if mode == "piece_drift":
        out = np.empty_like(images)
        for i in range(len(images)):
            f = images[i].astype(np.float32)
            f = f * float(rng.uniform(0.82, 1.18)) * rng.uniform(0.92, 1.08, size=(1, 1, 3)).astype(np.float32)
            f = np.clip(f, 0, 255).astype(np.uint8)
            noise = rng.normal(0.0, 6.0, size=f.shape).astype(np.float32)
            out[i] = np.clip(f.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return out
    if mode == "severe":
        params = dict(CORRUPTIONS["severe"])
        if "cast" in params:
            b, g, r = params["cast"]
            params["cast"] = (r, g, b)
        canvas = _reconstruct_canvas(images, piece_ids, gt, rows, cols)
        degraded = apply_corruption(canvas, params, rng)
        return _slice_canvas(degraded, piece_ids, gt, rows, cols, erosion=int(params.get("erosion", 0)))
    raise ValueError(mode)


def build_train_bundles_v2(allowed_objects: set[str]) -> dict:
    train_root = BM2 / "train_clean"
    manifest = load_manifest(train_root)
    gt_all = load_ground_truth(train_root)
    bundles = {}
    for pid in list_puzzles(train_root):
        if str(manifest[pid].object_id) not in allowed_objects:
            continue
        pz = load_puzzle(train_root, pid)
        R, C = pz.meta.rows, pz.meta.cols
        seed_base = zlib.crc32(pid.encode()) % 100000
        for mi, mode in enumerate(AUG_MODES):
            rng = np.random.default_rng(seed_base + mi * 131)
            imgs = _augment_puzzle_v2(pz.images, pz.piece_ids, gt_all[pid], R, C, mode, rng)
            bundles[f"{pid}__{mode}"] = extract_features_v2(imgs, pz.piece_ids, gt_all[pid], R, C)
    return bundles


def eval_suite(
    suite_name: str,
    root: Path,
    methods: list[str],
    domain_of: dict[str, str],
    *,
    model_v1=None,
    model_v2_all=None,
    model_v2_art=None,
) -> list[dict]:
    gt_all = load_ground_truth(root)
    manifest = load_manifest(root)
    rows_out: list[dict] = []

    for pid in list_puzzles(root):
        pz = load_puzzle(root, pid)
        R, C_cols = pz.meta.rows, pz.meta.cols
        oid = str(manifest[pid].object_id)
        domain = domain_of.get(oid, "art")
        g = gt_all[pid]

        # Precompute compat / features shared across methods for fair & fast evaluation
        t_mgc0 = time.perf_counter()
        C_mgc = mgc_matrices(pz.images, piece_ids=pz.piece_ids)
        dt_mgc = time.perf_counter() - t_mgc0

        b_v1 = None
        if model_v1 is not None and "learned_v1" in methods:
            b_v1 = extract_features_v1(pz.images, C_mgc, None, R, C_cols)

        b_v2 = None
        dt_feat_v2 = 0.0
        C_v2_all = C_v2_art = None
        if any(m.startswith("hgb_v2") for m in methods):
            t_f0 = time.perf_counter()
            b_v2 = extract_features_v2(pz.images, pz.piece_ids, None, R, C_cols)
            dt_feat_v2 = time.perf_counter() - t_f0
            if model_v2_all is not None:
                C_v2_all = predict_hgb_v2(model_v2_all, b_v2)
            if model_v2_art is not None:
                C_v2_art = predict_hgb_v2(model_v2_art, b_v2)

        for method in methods:
            t0 = time.perf_counter()
            unc = {}
            if method == "mgc_bb":
                res = assemble(C_mgc, R, C_cols)
                dt = dt_mgc + (time.perf_counter() - t0)
            elif method == "mgc_portfolio_v2":
                res = solve_portfolio(C_mgc, R, C_cols, cyclic_repair=True)
                dt = dt_mgc + (time.perf_counter() - t0)
            elif method == "irls_lp":
                res = solve_irls_lp(C_mgc, R, C_cols)
                dt = dt_mgc + (time.perf_counter() - t0)
            elif method == "learned_v1":
                LH, LV = predict_v1(model_v1, b_v1)
                Cf = fuse_v1(C_mgc, LH, LV, 0.0)
                res = assemble(Cf, R, C_cols)
                dt = dt_mgc + (time.perf_counter() - t0)
            elif method == "hgb_v2_bb":
                res = assemble(C_v2_all, R, C_cols)
                dt = dt_feat_v2 + (time.perf_counter() - t0)
            elif method == "hgb_v2_hybrid":
                res = solve_hybrid_v2(C_v2_all, R, C_cols, top_k_candidates=4)
                unc = dict(res.uncertainty)
                dt = dt_feat_v2 + (time.perf_counter() - t0)
            elif method == "hgb_v2_art_transfer":
                res = solve_hybrid_v2(C_v2_art, R, C_cols, top_k_candidates=4)
                dt = dt_feat_v2 + (time.perf_counter() - t0)
            else:
                raise ValueError(method)

            m = evaluate_prediction(res.assignment, g, R, C_cols)
            row = {
                "suite": suite_name,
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
            for k in ("pointer_viol_rate", "mutual_viol_rate", "mean_seam_margin", "top2_energy_gap", "is_low_confidence"):
                if k in unc:
                    row[k] = unc[k]
            rows_out.append(row)
    return rows_out


def _df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def make_plots(df: pd.DataFrame) -> None:
    # 1. Gap scaling curve
    gap_df = df[df["suite"].str.startswith("gap_ladder/gap_")].copy()
    if not gap_df.empty:
        gap_df["gap_px"] = gap_df["suite"].str.extract(r"gap_(\d+)").astype(int)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        for method, grp in gap_df.groupby("method"):
            agg = grp.groupby("gap_px")[["exact_solve", "placement_acc"]].mean().reset_index()
            axes[0].plot(agg["gap_px"], agg["exact_solve"] * 100.0, marker="o", linewidth=2, label=method)
            axes[1].plot(agg["gap_px"], agg["placement_acc"] * 100.0, marker="s", linewidth=2, label=method)
        axes[0].set_title("Exact Solve Rate vs Physical Gap (6x8)")
        axes[0].set_xlabel("Physical Gap (px)")
        axes[0].set_ylabel("Exact Solve (%)")
        axes[0].set_xticks([0, 2, 4, 8, 12])
        axes[0].grid(alpha=0.3)
        axes[0].legend(fontsize=8)

        axes[1].set_title("Placement Accuracy vs Physical Gap (6x8)")
        axes[1].set_xlabel("Physical Gap (px)")
        axes[1].set_ylabel("Placement Accuracy (%)")
        axes[1].set_xticks([0, 2, 4, 8, 12])
        axes[1].grid(alpha=0.3)
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "gap_scaling_curve.png", dpi=180)
        plt.close(fig)

    # 2. Domain & stress comparison
    key_suites = ["clean_4domain", "piece_drift", "shred_strip", "jitter_crop", "stress/severe"]
    sub = df[df["suite"].isin(key_suites) & df["method"].isin(["mgc_portfolio_v2", "learned_v1", "hgb_v2_bb", "hgb_v2_hybrid"])]
    if not sub.empty:
        piv = sub.groupby(["suite", "method"])["placement_acc"].mean().unstack("method") * 100.0
        piv = piv.reindex([s for s in key_suites if s in piv.index])
        ax = piv.plot(kind="bar", figsize=(10.5, 4.8), rot=15)
        ax.set_title("Placement Accuracy Across Real-World Suites (%)")
        ax.set_ylabel("Placement Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(title="Method", fontsize=8)
        plt.tight_layout()
        plt.savefig(OUT / "domain_and_stress_comparison.png", dpi=180)
        plt.close()

    # 3. Uncertainty calibration on hgb_v2_hybrid
    hyb = df[(df["method"] == "hgb_v2_hybrid") & df["pointer_viol_rate"].notna()].copy()
    if not hyb.empty and hyb["exact_solve"].nunique() == 2:
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        solved = hyb[hyb["exact_solve"] == 1]["pointer_viol_rate"]
        failed = hyb[hyb["exact_solve"] == 0]["pointer_viol_rate"]
        ax.hist(solved, bins=20, alpha=0.65, label=f"Exact=1 (n={len(solved)})", density=True)
        ax.hist(failed, bins=20, alpha=0.65, label=f"Exact=0 (n={len(failed)})", density=True)
        auc = roc_auc_score(1 - hyb["exact_solve"], hyb["pointer_viol_rate"])
        ax.set_title(f"Unsupervised Uncertainty Calibration (Failure AUROC = {auc:.3f})")
        ax.set_xlabel("Pointer Violation Rate")
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUT / "uncertainty_calibration.png", dpi=180)
        plt.close()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    splits = json.loads((BM2 / "splits_5axis.json").read_text(encoding="utf-8"))
    sources = json.loads((BM2 / "sources.json").read_text(encoding="utf-8"))
    domain_of = {str(r["object_id"]): r["domain"] for r in sources["images"]}

    train_all = set(splits["train_objects"]) - set(CORRUPTION_OBJECTS)
    test_all = set(splits["test_objects"])
    assert not (train_all & test_all), "Train/test leakage!"
    assert not (train_all & set(CORRUPTION_OBJECTS)), "Train overlaps old stress test objects!"

    art_train = set(splits["domain_splits"]["art"]["train"]) - set(CORRUPTION_OBJECTS)

    print("Building v2 training bundles...")
    t0 = time.perf_counter()
    bundles_all = build_train_bundles_v2(train_all)
    print(f"  {len(bundles_all)} bundles built in {time.perf_counter()-t0:.1f}s")

    t0 = time.perf_counter()
    model_v2_all = train_hgb_v2(bundles_all, list(bundles_all.keys()), seed=0)
    save_model_v2(model_v2_all, OUT / "hgb_v2_all.joblib")
    print(f"  trained hgb_v2_all in {time.perf_counter()-t0:.1f}s")

    art_pids = [k for k in bundles_all if k.split("_")[0] in art_train]
    model_v2_art = train_hgb_v2(bundles_all, art_pids, seed=0)
    save_model_v2(model_v2_art, OUT / "hgb_v2_art.joblib")
    print(f"  trained hgb_v2_art on {len(art_pids)} bundles")

    v1_path = ROOT / "results" / "stress_robust" / "robust_model.joblib"
    if not v1_path.exists():
        v1_path = ROOT / "results" / "learned_model.joblib"
    model_v1 = load_model_v1(v1_path) if v1_path.exists() else None
    print(f"  loaded learned_v1 from {v1_path.name if model_v1 is not None else 'None'}")

    all_rows: list[dict] = []

    # 1. original69 (classical + IRLS-LP comparison)
    print("Eval original69...")
    all_rows.extend(eval_suite("original69", DEFAULT_DATA_ROOT, ["mgc_bb", "mgc_portfolio_v2", "irls_lp"], domain_of))

    # 2. stress/corruptions/severe
    print("Eval stress/severe...")
    m_std = ["mgc_bb", "mgc_portfolio_v2", "irls_lp", "hgb_v2_bb", "hgb_v2_hybrid"]
    if model_v1 is not None:
        m_std.insert(3, "learned_v1")
    all_rows.extend(eval_suite("stress/severe", STRESS / "corruptions" / "severe", m_std, domain_of, model_v1=model_v1, model_v2_all=model_v2_all))

    # 3. benchmark_v2/clean_4domain (including cross-domain art transfer)
    print("Eval clean_4domain...")
    m_clean = m_std + ["hgb_v2_art_transfer"]
    all_rows.extend(eval_suite("clean_4domain", BM2 / "suites" / "clean_4domain", m_clean, domain_of, model_v1=model_v1, model_v2_all=model_v2_all, model_v2_art=model_v2_art))

    # 4. benchmark_v2/gap_ladder
    for g in [0, 2, 4, 8, 12]:
        print(f"Eval gap_ladder/gap_{g}...")
        m_gap = ["mgc_portfolio_v2", "irls_lp", "hgb_v2_bb", "hgb_v2_hybrid"]
        if model_v1 is not None:
            m_gap.insert(2, "learned_v1")
        all_rows.extend(eval_suite(f"gap_ladder/gap_{g}", BM2 / "suites" / "gap_ladder" / f"gap_{g}", m_gap, domain_of, model_v1=model_v1, model_v2_all=model_v2_all))

    # 5. piece_drift, shred_strip, jitter_crop
    print("Eval piece_drift...")
    all_rows.extend(eval_suite("piece_drift", BM2 / "suites" / "piece_drift", m_std, domain_of, model_v1=model_v1, model_v2_all=model_v2_all))
    print("Eval shred_strip...")
    all_rows.extend(eval_suite("shred_strip", BM2 / "suites" / "shred_strip", ["mgc_bb", "hgb_v2_bb", "hgb_v2_hybrid"], domain_of, model_v2_all=model_v2_all))
    print("Eval jitter_crop...")
    all_rows.extend(eval_suite("jitter_crop", BM2 / "suites" / "jitter_crop", ["mgc_portfolio_v2", "hgb_v2_bb", "hgb_v2_hybrid"] + (["learned_v1"] if model_v1 is not None else []), domain_of, model_v1=model_v1, model_v2_all=model_v2_all))

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT / "runs.csv", index=False)

    agg = (
        df.groupby(["suite", "method"])
        .agg(
            n=("puzzle_id", "count"),
            exact=("exact_solve", "sum"),
            exact_rate=("exact_solve", "mean"),
            placement=("placement_acc", "mean"),
            neighbor_h=("neighbor_h_acc", "mean"),
            neighbor_v=("neighbor_v_acc", "mean"),
            runtime_med=("runtime_s", "median"),
        )
        .reset_index()
        .round(4)
    )
    agg.to_csv(OUT / "summary.csv", index=False)

    # Write clean markdown report
    lines = ["# Phase 1 v2 Evaluation Summary", ""]
    lines.append("## Overall by Suite & Method")
    lines.append("")
    lines.append(_df_to_md(agg))
    lines.append("")

    # Domain breakdown on clean_4domain
    dom = (
        df[df["suite"] == "clean_4domain"]
        .groupby(["domain", "method"])
        .agg(n=("puzzle_id", "count"), exact=("exact_solve", "sum"), placement=("placement_acc", "mean"))
        .reset_index()
        .round(4)
    )
    lines.append("## Clean 4-Domain Breakdown")
    lines.append("")
    lines.append(_df_to_md(dom))
    lines.append("")

    # Stress severe by size
    sev = (
        df[df["suite"] == "stress/severe"]
        .groupby(["size", "method"])
        .agg(n=("puzzle_id", "count"), exact=("exact_solve", "sum"), placement=("placement_acc", "mean"))
        .reset_index()
        .round(4)
    )
    lines.append("## Stress Severe Breakdown by Size")
    lines.append("")
    lines.append(_df_to_md(sev))
    lines.append("")

    hyb = df[(df["method"] == "hgb_v2_hybrid") & df["pointer_viol_rate"].notna()]
    if not hyb.empty and hyb["exact_solve"].nunique() == 2:
        auc_ptr = roc_auc_score(1 - hyb["exact_solve"], hyb["pointer_viol_rate"])
        auc_mut = roc_auc_score(1 - hyb["exact_solve"], hyb["mutual_viol_rate"])
        lines.append(f"## Uncertainty Calibration (hgb_v2_hybrid, n={len(hyb)})")
        lines.append(f"- Failure AUROC (`pointer_viol_rate`): **{auc_ptr:.4f}**")
        lines.append(f"- Failure AUROC (`mutual_viol_rate`): **{auc_mut:.4f}**")
        lines.append("")

    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    make_plots(df)
    print(agg.to_string(index=False))
    print(f"\nSaved Phase 1 v2 results under {OUT}")


if __name__ == "__main__":
    main()
