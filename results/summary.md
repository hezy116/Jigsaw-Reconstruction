# Results summary

## Classical methods (all 69 puzzles)

| method | size | n | placement | placement_incl_fail | neighbor_h | neighbor_v | exact | exact_rate | success | runtime_median_s |
|---|---|---|---|---|---|---|---|---|---|---|
| l1_bb | 4x5 | 23 | 0.0239 | 0.0239 | 0.0462 | 0.0290 | 0 | 0.0000 | 23 | 0.0051 |
| l1_bb | 6x8 | 23 | 0.0154 | 0.0154 | 0.0238 | 0.0163 | 0 | 0.0000 | 23 | 0.0163 |
| l1_bb | 8x10 | 23 | 0.0130 | 0.0130 | 0.0199 | 0.0099 | 0 | 0.0000 | 23 | 0.0403 |
| lp | 4x5 | 23 | 0.9457 | 0.9457 | 0.9266 | 0.9623 | 20 | 0.8696 | 23 | 0.0907 |
| lp | 6x8 | 23 | 0.5208 | 0.5208 | 0.6325 | 0.6674 | 6 | 0.2609 | 23 | 0.3578 |
| lp | 8x10 | 23 | 0.1391 | 0.1391 | 0.3557 | 0.3578 | 1 | 0.0435 | 23 | 0.8696 |
| mgc_bb | 4x5 | 23 | 0.6500 | 0.6500 | 0.8614 | 0.9043 | 14 | 0.6087 | 23 | 0.0667 |
| mgc_bb | 6x8 | 23 | 0.5100 | 0.5100 | 0.8737 | 0.9359 | 11 | 0.4783 | 23 | 0.1864 |
| mgc_bb | 8x10 | 23 | 0.6109 | 0.6109 | 0.9010 | 0.9242 | 14 | 0.6087 | 23 | 0.3596 |
| mgc_bb_repair | 4x5 | 23 | 0.6696 | 0.6696 | 0.8587 | 0.8551 | 14 | 0.6087 | 23 | 0.0729 |
| mgc_bb_repair | 6x8 | 23 | 0.5245 | 0.5245 | 0.8551 | 0.9043 | 11 | 0.4783 | 23 | 0.2370 |
| mgc_bb_repair | 8x10 | 23 | 0.6152 | 0.6152 | 0.8780 | 0.8938 | 14 | 0.6087 | 23 | 0.4588 |
| mgc_pointer | 4x5 | 23 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 23 | 1.0000 | 23 | 0.0663 |
| mgc_pointer | 6x8 | 23 | 1.0000 | 0.8261 | 1.0000 | 1.0000 | 19 | 0.8261 | 19 | 0.1828 |
| mgc_pointer | 8x10 | 23 | 1.0000 | 0.6957 | 1.0000 | 1.0000 | 16 | 0.6957 | 16 | 0.3474 |
| mgc_portfolio | 4x5 | 23 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 23 | 1.0000 | 23 | 0.0641 |
| mgc_portfolio | 6x8 | 23 | 0.9565 | 0.9565 | 0.9938 | 0.9989 | 22 | 0.9565 | 23 | 0.1892 |
| mgc_portfolio | 8x10 | 23 | 0.8696 | 0.8696 | 0.9656 | 0.9783 | 20 | 0.8696 | 23 | 0.3668 |

## Learned seam classifier (grouped OOF by object_id)

`alpha=0` is learned-only; `alpha=1` is rank-normalized MGC.

| alpha | size | n | placement | neighbor_h | neighbor_v | exact |
|---|---|---|---|---|---|---|
| 0.0000 | 4x5 | 23 | 1.0000 | 1.0000 | 1.0000 | 23 |
| 0.0000 | 6x8 | 23 | 1.0000 | 1.0000 | 1.0000 | 23 |
| 0.0000 | 8x10 | 23 | 1.0000 | 1.0000 | 1.0000 | 23 |
| 0.2500 | 4x5 | 23 | 0.9565 | 0.9837 | 0.9855 | 22 |
| 0.2500 | 6x8 | 23 | 1.0000 | 1.0000 | 1.0000 | 23 |
| 0.2500 | 8x10 | 23 | 1.0000 | 1.0000 | 1.0000 | 23 |
| 0.5000 | 4x5 | 23 | 0.6087 | 0.9293 | 0.9043 | 14 |
| 0.5000 | 6x8 | 23 | 0.7346 | 0.9648 | 0.9250 | 16 |
| 0.5000 | 8x10 | 23 | 0.7832 | 0.9511 | 0.9466 | 18 |
| 0.7500 | 4x5 | 23 | 0.4804 | 0.8750 | 0.8000 | 11 |
| 0.7500 | 6x8 | 23 | 0.4248 | 0.9130 | 0.8543 | 9 |
| 0.7500 | 8x10 | 23 | 0.3918 | 0.9058 | 0.8752 | 9 |
| 1.0000 | 4x5 | 23 | 0.3478 | 0.8370 | 0.7884 | 8 |
| 1.0000 | 6x8 | 23 | 0.5489 | 0.9337 | 0.9043 | 12 |
| 1.0000 | 8x10 | 23 | 0.5217 | 0.9450 | 0.9000 | 12 |

Pair ranking (all true adjacent pairs):

| model | top1_h | top1_v | mrr_h | mrr_v |
|---|---|---|---|---|
| learned | 0.9913 | 0.9976 | 0.9935 | 0.9980 |
| MGC | 0.9906 | 0.9965 | 0.9931 | 0.9976 |

## Non-exact puzzles (MGC portfolio)

Full lists are in `runs.csv`. Non-exact counts: l1_bb=69/69, mgc_bb=30/69, mgc_bb_repair=30/69, mgc_pointer=11/69, mgc_portfolio=4/69, lp=42/69.

| method | size | puzzle_id | placement_acc | neighbor_h_acc | neighbor_v_acc | status |
|---|---|---|---|---|---|---|
| mgc_portfolio | 8x10 | 435617_8x10 | 0.0000 | 0.8060 | 0.9430 | fallback_viol=14 |
| mgc_portfolio | 8x10 | 436879_8x10 | 0.0000 | 0.5970 | 0.6140 | fallback_viol=56 |
| mgc_portfolio | 6x8 | 437189_6x8 | 0.0000 | 0.8570 | 0.9750 | fallback_viol=9 |
| mgc_portfolio | 8x10 | 437273_8x10 | 0.0000 | 0.8060 | 0.9430 | fallback_viol=18 |

## Open-license extra set

- 8 Cleveland Museum of Art CC0 images × 3 sizes = 24 puzzles.
- MGC portfolio 24/24 exact; learned external 24/24; LP 12/24; L1 0/24.
- Sources/license/SHA256: `../data/open-license/sources.json`.
- Details and representative reconstructions: `extra/README.md`.

## Figures

- `figures/exact_rate_by_size.png` — exact-solve rate by grid size
- `figures/placement_by_size.png` — placement accuracy by grid size
- `figures/runtime_by_size.png` — median runtime (classical methods)
- `figures/content_exact.png` — exact solves by content stratum
- `figures/difficulty_by_regime.png` — exact rate by flat/medium/detail regime
- `extra/representative_reconstructions.png` — 3 sizes on the extra set
