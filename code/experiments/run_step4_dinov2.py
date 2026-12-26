"""Step 4: DINOv2 semantic seam features + unary position prior training & eval.

Run from jigsaw-project/code:
    python -u experiments/run_step4_dinov2.py
"""

from __future__ import annotations

import json
import sys
import time
import zlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
BM2 = ROOT / "data" / "benchmark_v2"
STRESS = ROOT / "data" / "stress"
CACHE_DIR = BM2 / "dino_cache"
OUT = ROOT / "results" / "phase2_vfm"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_phase1_eval import _augment_puzzle_v2, _df_to_md  # noqa: E402
from jigsaw.evaluate import load_ground_truth  # noqa: E402
from jigsaw.features_v2 import (  # noqa: E402
    FeatureBundleV2,
    extract_features_v2,
    predict_hgb_v2,
    save_model_v2,
    train_hgb_v2,
)
from jigsaw.global_opt import solve_hybrid_v2  # noqa: E402
from jigsaw.io import list_puzzles, load_manifest, load_puzzle  # noqa: E402
from jigsaw.metrics import evaluate_prediction  # noqa: E402
from jigsaw.stress import CORRUPTION_OBJECTS  # noqa: E402
from jigsaw.vfm_dinov2 import (  # noqa: E402
    DinoPositionPrior,
    DinoV2Extractor,
    dinov2_seam_features,
    piece_descriptors,
)

TRAIN_AUGS = ["clean", "gap_4", "gap_12", "piece_drift", "severe"]


def _combine_bundle(b_v2: FeatureBundleV2, cls_tok: np.ndarray, patch_grid: np.ndarray) -> FeatureBundleV2:
    XH_d, XV_d, d_names = dinov2_seam_features(patch_grid, cls_tok)
    return FeatureBundleV2(
        piece_ids=b_v2.piece_ids,
        rows=b_v2.rows,
        cols=b_v2.cols,
        X_H=np.hstack([b_v2.X_H, XH_d]).astype(np.float32),
        X_V=np.hstack([b_v2.X_V, XV_d]).astype(np.float32),
        y_H=b_v2.y_H,
        y_V=b_v2.y_V,
        C_mgc=b_v2.C_mgc,
        C_lab=b_v2.C_lab,
        feature_names=b_v2.feature_names + d_names,
    )


def _dino_only_bundle(b_v2: FeatureBundleV2, cls_tok: np.ndarray, patch_grid: np.ndarray) -> FeatureBundleV2:
    XH_d, XV_d, d_names = dinov2_seam_features(patch_grid, cls_tok)
    return FeatureBundleV2(
        piece_ids=b_v2.piece_ids,
        rows=b_v2.rows,
        cols=b_v2.cols,
        X_H=XH_d,
        X_V=XV_d,
        y_H=b_v2.y_H,
        y_V=b_v2.y_V,
        C_mgc=b_v2.C_mgc,
        C_lab=b_v2.C_lab,
        feature_names=d_names,
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    splits = json.loads((BM2 / "splits_5axis.json").read_text(encoding="utf-8"))
    sources = json.loads((BM2 / "sources.json").read_text(encoding="utf-8"))
    domain_of = {str(r["object_id"]): r["domain"] for r in sources["images"]}

    train_all = set(splits["train_objects"]) - set(CORRUPTION_OBJECTS)
    test_all = set(splits["test_objects"])
    assert not (train_all & test_all)

    dino_path = ROOT / "data" / "weights" / "dinov2-small"
    extractor = DinoV2Extractor(
        model_name=str(dino_path) if dino_path.exists() else "facebook/dinov2-small",
        img_size=112,
        batch_size=32,
    )

    # 1. Build training bundles (4x5 and 6x8 across 5 aug modes) + position prior dataset
    print("Building DINOv2 training bundles & position prior dataset...")
    t0 = time.perf_counter()
    train_root = BM2 / "train_clean"
    manifest_tr = load_manifest(train_root)
    gt_tr = load_ground_truth(train_root)

    bundles_v3 = {}
    bundles_dino = {}
    pos_descs, pos_y, pos_x, pos_t, pos_b, pos_l, pos_r = [], [], [], [], [], [], []

    for pid in list_puzzles(train_root):
        if str(manifest_tr[pid].object_id) not in train_all:
            continue
        pz = load_puzzle(train_root, pid)
        R, C_cols = pz.meta.rows, pz.meta.cols
        seed_base = zlib.crc32(pid.encode()) % 100000

        # Position prior uses all 3 sizes on clean + gap_8/piece_drift on 6x8
        modes_for_pid = TRAIN_AUGS if (R, C_cols) in [(4, 5), (6, 8)] else ["clean"]
        for mi, mode in enumerate(modes_for_pid):
            rng = np.random.default_rng(seed_base + mi * 131)
            imgs = _augment_puzzle_v2(pz.images, pz.piece_ids, gt_tr[pid], R, C_cols, mode, rng)
            cache_p = CACHE_DIR / "train" / f"{pid}__{mode}.npz"
            cls_tok, patch_grid = extractor.extract(imgs, cache_path=cache_p)

            # Collect position prior targets
            if mode in ("clean", "gap_12", "piece_drift"):
                desc = piece_descriptors(patch_grid, cls_tok)
                pos_descs.append(desc)
                g_map = gt_tr[pid]
                for idx_i, piece_id in enumerate(pz.piece_ids):
                    rr, cc = g_map[piece_id]
                    pos_y.append(rr / max(1, R - 1))
                    pos_x.append(cc / max(1, C_cols - 1))
                    pos_t.append(int(rr == 0))
                    pos_b.append(int(rr == R - 1))
                    pos_l.append(int(cc == 0))
                    pos_r.append(int(cc == C_cols - 1))

            if (R, C_cols) in [(4, 5), (6, 8)]:
                b_v2 = extract_features_v2(imgs, pz.piece_ids, gt_tr[pid], R, C_cols)
                key = f"{pid}__{mode}"
                bundles_v3[key] = _combine_bundle(b_v2, cls_tok, patch_grid)
                bundles_dino[key] = _dino_only_bundle(b_v2, cls_tok, patch_grid)

    print(f"  built {len(bundles_v3)} v3 bundles in {time.perf_counter()-t0:.1f}s")

    prior = DinoPositionPrior.fit(
        np.vstack(pos_descs),
        np.asarray(pos_y, dtype=np.float32),
        np.asarray(pos_x, dtype=np.float32),
        np.asarray(pos_t, dtype=np.int32),
        np.asarray(pos_b, dtype=np.int32),
        np.asarray(pos_l, dtype=np.int32),
        np.asarray(pos_r, dtype=np.int32),
    )
    joblib.dump(prior, OUT / "dino_prior.joblib")

    t0 = time.perf_counter()
    model_v3 = train_hgb_v2(bundles_v3, list(bundles_v3.keys()), seed=0)
    save_model_v2(model_v3, OUT / "hgb_v3_dino.joblib")
    model_dino = train_hgb_v2(bundles_dino, list(bundles_dino.keys()), seed=0)
    save_model_v2(model_dino, OUT / "hgb_dino_only.joblib")
    print(f"  trained hgb_v3_dino & hgb_dino_only in {time.perf_counter()-t0:.1f}s")

    # 2. Evaluate on key suites + position prior generalization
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

    vlm_pool_suites = {"gap_ladder/gap_8", "gap_ladder/gap_12", "piece_drift", "stress/severe"}
    step4_candidates: list[dict] = []
    rows_out: list[dict] = []
    prior_y_true, prior_y_pred, prior_x_true, prior_x_pred = [], [], [], []
    prior_t_true, prior_t_prob = [], []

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
            cls_tok, patch_grid = extractor.extract(
                pz.images, cache_path=CACHE_DIR / sname.replace("/", "__") / f"{pid}.npz"
            )
            b_v2 = extract_features_v2(pz.images, pz.piece_ids, None, R, C_cols)
            b_v3 = _combine_bundle(b_v2, cls_tok, patch_grid)
            b_d = _dino_only_bundle(b_v2, cls_tok, patch_grid)
            dt_feat = time.perf_counter() - t0

            U = prior.predict_unary(patch_grid, cls_tok, R, C_cols)
            if sname == "clean_4domain":
                desc = piece_descriptors(patch_grid, cls_tok)
                yh = np.clip(prior.reg_y.predict(desc), 0.0, 1.0)
                xh = np.clip(prior.reg_x.predict(desc), 0.0, 1.0)
                pt = prior.clf_top.predict_proba(desc)[:, 1]
                for idx_i, piece_id in enumerate(pz.piece_ids):
                    rr, cc = g[piece_id]
                    prior_y_true.append(rr / max(1, R - 1))
                    prior_x_true.append(cc / max(1, C_cols - 1))
                    prior_y_pred.append(float(yh[idx_i]))
                    prior_x_pred.append(float(xh[idx_i]))
                    prior_t_true.append(int(rr == 0))
                    prior_t_prob.append(float(pt[idx_i]))

            C_dino = predict_hgb_v2(model_dino, b_d)
            C_v3 = predict_hgb_v2(model_v3, b_v3)

            for method, C_mat, u_mat, u_w in [
                ("dino_only_hybrid", C_dino, None, 0.0),
                ("hgb_v3_dino_no_unary", C_v3, None, 0.0),
                ("hgb_v3_dino_unary", C_v3, U, 0.35),
            ]:
                ts = time.perf_counter()
                res = solve_hybrid_v2(C_mat, R, C_cols, unary=u_mat, unary_weight=u_w, top_k_candidates=4)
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
                        "pointer_viol_rate": res.uncertainty["pointer_viol_rate"],
                        "mutual_viol_rate": res.uncertainty["mutual_viol_rate"],
                    }
                )
                if method == "hgb_v3_dino_unary" and sname in vlm_pool_suites:
                    step4_candidates.append(
                        {
                            "suite": sname,
                            "root": str(root),
                            "domain": domain,
                            "size": f"{R}x{C_cols}",
                            "rows": R,
                            "cols": C_cols,
                            "puzzle_id": pid,
                            "candidates": [{str(k): list(v) for k, v in cand.items()} for cand in res.candidates],
                            "uncertainty": res.uncertainty,
                            "C_H": C_mat.H.tolist(),
                            "C_V": C_mat.V.tolist(),
                            "piece_ids": C_mat.piece_ids,
                            "U": U.tolist(),
                        }
                    )

    (OUT / "step4_candidates.json").write_text(json.dumps(step4_candidates), encoding="utf-8")

    df = pd.DataFrame(rows_out)
    df.to_csv(OUT / "step4_runs.csv", index=False)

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
    agg.to_csv(OUT / "step4_summary.csv", index=False)

    lines = ["# Step 4 DINOv2 + Unary Position Prior Summary", ""]
    if prior_y_true:
        mae_y = mean_absolute_error(prior_y_true, prior_y_pred)
        mae_x = mean_absolute_error(prior_x_true, prior_x_pred)
        auc_top = roc_auc_score(prior_t_true, prior_t_prob)
        lines += [
            "## Unseen-Object Unary Position Prior Accuracy (`clean_4domain`)",
            f"- Normalized Row (y) MAE: **{mae_y:.4f}**",
            f"- Normalized Col (x) MAE: **{mae_x:.4f}**",
            f"- Top-Border Detection AUROC: **{auc_top:.4f}**",
            "",
        ]
    lines += ["## Results by Suite & Method", "", _df_to_md(agg), ""]
    (OUT / "step4_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
