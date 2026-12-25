"""Build a concise results summary from the CSV files.

Usage (from jigsaw-project/code):
    python experiments/summarize.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
RESULTS = ROOT / "results"


def md_table(df: pd.DataFrame, index: bool = False) -> str:
    d = df.reset_index() if index else df.copy()
    cols = list(d.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |"]
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for _, row in d.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append("nan" if np.isnan(v) else f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    runs = pd.read_csv(RESULTS / "runs.csv")
    runs["placement_incl_fail"] = runs["placement_acc"].fillna(0.0)
    runs["success"] = (runs["status"] != "no_grid").astype(int)
    agg = (
        runs.groupby(["method", "size"])
        .agg(
            n=("puzzle_id", "count"),
            placement=("placement_acc", "mean"),
            placement_incl_fail=("placement_incl_fail", "mean"),
            neighbor_h=("neighbor_h_acc", "mean"),
            neighbor_v=("neighbor_v_acc", "mean"),
            exact=("exact_solve", "sum"),
            success=("success", "sum"),
            runtime_median_s=("runtime_s", "median"),
        )
        .reset_index()
        .round(4)
    )
    agg["exact_rate"] = (agg["exact"] / agg["n"]).round(4)

    lines = ["# Results summary", ""]
    lines.append("## Classical methods (all 69 puzzles)")
    lines.append("")
    lines.append(
        md_table(
            agg[
                [
                    "method",
                    "size",
                    "n",
                    "placement",
                    "placement_incl_fail",
                    "neighbor_h",
                    "neighbor_v",
                    "exact",
                    "exact_rate",
                    "success",
                    "runtime_median_s",
                ]
            ]
        )
    )
    lines.append("")

    learned_file = RESULTS / "learned_oof.csv"
    if learned_file.exists():
        lr = pd.read_csv(learned_file)
        la = (
            lr.groupby(["alpha", "size"])
            .agg(
                n=("puzzle_id", "count"),
                placement=("placement_acc", "mean"),
                neighbor_h=("neighbor_h_acc", "mean"),
                neighbor_v=("neighbor_v_acc", "mean"),
                exact=("exact_solve", "sum"),
            )
            .reset_index()
            .round(4)
        )
        lines.append("## Learned seam classifier (grouped OOF by object_id)")
        lines.append("")
        lines.append("`alpha=0` is learned-only; `alpha=1` is rank-normalized MGC.")
        lines.append("")
        lines.append(md_table(la))
        lines.append("")
        meta_file = RESULTS / "learned_summary.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            lines.append("Pair ranking (all true adjacent pairs):")
            lines.append("")
            pair = pd.DataFrame(
                [
                    dict(model="learned", **meta["learned_pair_metrics"]),
                    dict(model="MGC", **meta["mgc_pair_metrics"]),
                ]
            )
            pair = pair[["model", "top1_h", "top1_v", "mrr_h", "mrr_v"]].round(4)
            lines.append(md_table(pair))
            lines.append("")

    bad = runs[(runs["exact_solve"] == 0) & (runs["method"] == "mgc_portfolio")][
        ["method", "size", "puzzle_id", "placement_acc", "neighbor_h_acc", "neighbor_v_acc", "status"]
    ]
    lines.append("## Non-exact puzzles (MGC portfolio)")
    lines.append("")
    lines.append(
        "Full lists are in `runs.csv`. Non-exact counts: "
        + ", ".join(
            f"{m}={int(((runs['method'] == m) & (runs['exact_solve'] == 0)).sum())}/69"
            for m in ["l1_bb", "mgc_bb", "mgc_bb_repair", "mgc_pointer", "mgc_portfolio", "lp"]
        )
        + "."
    )
    lines.append("")
    lines.append(md_table(bad.round(3)))
    lines.append("")

    lines.append("## Open-license extra set")
    lines.append("")
    lines.append("- 8 Cleveland Museum of Art CC0 images × 3 sizes = 24 puzzles.")
    lines.append("- MGC portfolio 24/24 exact; learned external 24/24; LP 12/24; L1 0/24.")
    lines.append("- Sources/license/SHA256: `../data/open-license/sources.json`.")
    lines.append("- Details and representative reconstructions: `extra/README.md`.")
    lines.append("")

    lines.append("## Figures")
    lines.append("")
    lines.append("- `figures/exact_rate_by_size.png` — exact-solve rate by grid size")
    lines.append("- `figures/placement_by_size.png` — placement accuracy by grid size")
    lines.append("- `figures/runtime_by_size.png` — median runtime (classical methods)")
    lines.append("- `figures/content_exact.png` — exact solves by content stratum")
    lines.append("- `figures/difficulty_by_regime.png` — exact rate by flat/medium/detail regime")
    lines.append("- `extra/representative_reconstructions.png` — 3 sizes on the extra set")
    lines.append("")

    out = RESULTS / "summary.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
