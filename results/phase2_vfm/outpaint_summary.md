# Step 6 Outpaint-then-Match Summary (CPU Structure-Aware Outpainting)

> Note: Unattended SSH to `hezy@10.15.88.104` (CS172) requires interactive auth, so this table benchmarks O(N) CPU structure-aware outpainting locally. Ready-to-run cluster GPU scripts for SD-Inpainting are provided in `code/experiments/cluster_sd_outpaint.py` and `code/experiments/slurm_cs172_outpaint.sh`.

| suite | method | n | exact | exact_rate | placement | neighbor_h | neighbor_v |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gap_ladder/gap_12 | hgb_v2_outpaint | 24 | 3 | 0.125 | 0.3333 | 0.6171 | 0.6042 |
| gap_ladder/gap_12 | hgb_v3_dino_outpaint | 24 | 4 | 0.1667 | 0.4375 | 0.6488 | 0.6292 |
| gap_ladder/gap_12 | mgc_portfolio_outpaint | 24 | 0 | 0.0 | 0.0434 | 0.4157 | 0.4052 |
| gap_ladder/gap_8 | hgb_v2_outpaint | 24 | 11 | 0.4583 | 0.6432 | 0.8403 | 0.8458 |
| gap_ladder/gap_8 | hgb_v3_dino_outpaint | 24 | 15 | 0.625 | 0.8038 | 0.8611 | 0.8729 |
| gap_ladder/gap_8 | mgc_portfolio_outpaint | 24 | 0 | 0.0 | 0.0755 | 0.4722 | 0.4823 |
