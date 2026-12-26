# Step 4 DINOv2 + Unary Position Prior Summary

## Unseen-Object Unary Position Prior Accuracy (`clean_4domain`)
- Normalized Row (y) MAE: **0.2010**
- Normalized Col (x) MAE: **0.2145**
- Top-Border Detection AUROC: **0.9379**

## Results by Suite & Method

| suite | method | n | exact | exact_rate | placement | neighbor_h | neighbor_v | runtime_med |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean_4domain | dino_only_hybrid | 72 | 18 | 0.25 | 0.3228 | 0.5945 | 0.6212 | 3.9101 |
| clean_4domain | hgb_v3_dino_no_unary | 72 | 70 | 0.9722 | 0.9984 | 0.9973 | 0.9979 | 2.76 |
| clean_4domain | hgb_v3_dino_unary | 72 | 70 | 0.9722 | 0.9984 | 0.9973 | 0.9979 | 2.7876 |
| gap_ladder/gap_0 | dino_only_hybrid | 24 | 4 | 0.1667 | 0.2674 | 0.5942 | 0.599 | 3.8833 |
| gap_ladder/gap_0 | hgb_v3_dino_no_unary | 24 | 23 | 0.9583 | 0.9983 | 0.997 | 0.9979 | 2.73 |
| gap_ladder/gap_0 | hgb_v3_dino_unary | 24 | 23 | 0.9583 | 0.9983 | 0.997 | 0.9979 | 2.7751 |
| gap_ladder/gap_12 | dino_only_hybrid | 24 | 0 | 0.0 | 0.0226 | 0.2589 | 0.2844 | 3.7873 |
| gap_ladder/gap_12 | hgb_v3_dino_no_unary | 24 | 11 | 0.4583 | 0.5946 | 0.7877 | 0.7917 | 3.5023 |
| gap_ladder/gap_12 | hgb_v3_dino_unary | 24 | 12 | 0.5 | 0.7665 | 0.8214 | 0.7979 | 3.584 |
| gap_ladder/gap_2 | dino_only_hybrid | 24 | 3 | 0.125 | 0.2101 | 0.5476 | 0.5323 | 3.832 |
| gap_ladder/gap_2 | hgb_v3_dino_no_unary | 24 | 22 | 0.9167 | 0.9948 | 0.9921 | 0.9938 | 3.2712 |
| gap_ladder/gap_2 | hgb_v3_dino_unary | 24 | 22 | 0.9167 | 0.9948 | 0.9921 | 0.9938 | 3.2551 |
| gap_ladder/gap_4 | dino_only_hybrid | 24 | 0 | 0.0 | 0.1406 | 0.4673 | 0.4604 | 3.8328 |
| gap_ladder/gap_4 | hgb_v3_dino_no_unary | 24 | 19 | 0.7917 | 0.8655 | 0.9603 | 0.9427 | 3.294 |
| gap_ladder/gap_4 | hgb_v3_dino_unary | 24 | 19 | 0.7917 | 0.9609 | 0.9563 | 0.9542 | 3.2565 |
| gap_ladder/gap_8 | dino_only_hybrid | 24 | 1 | 0.0417 | 0.1059 | 0.3363 | 0.375 | 3.7952 |
| gap_ladder/gap_8 | hgb_v3_dino_no_unary | 24 | 15 | 0.625 | 0.763 | 0.8869 | 0.8844 | 3.4008 |
| gap_ladder/gap_8 | hgb_v3_dino_unary | 24 | 17 | 0.7083 | 0.8585 | 0.8938 | 0.8927 | 3.3652 |
| jitter_crop | dino_only_hybrid | 16 | 1 | 0.0625 | 0.2383 | 0.5967 | 0.6 | 3.8941 |
| jitter_crop | hgb_v3_dino_no_unary | 16 | 15 | 0.9375 | 0.9375 | 0.9911 | 1.0 | 3.1482 |
| jitter_crop | hgb_v3_dino_unary | 16 | 16 | 1.0 | 1.0 | 1.0 | 1.0 | 3.2258 |
| piece_drift | dino_only_hybrid | 24 | 0 | 0.0 | 0.0885 | 0.495 | 0.525 | 3.9028 |
| piece_drift | hgb_v3_dino_no_unary | 24 | 17 | 0.7083 | 0.8889 | 0.9306 | 0.9365 | 3.5224 |
| piece_drift | hgb_v3_dino_unary | 24 | 17 | 0.7083 | 0.8507 | 0.9236 | 0.9375 | 3.4486 |
| stress/severe | dino_only_hybrid | 24 | 2 | 0.0833 | 0.0957 | 0.4281 | 0.4125 | 3.9725 |
| stress/severe | hgb_v3_dino_no_unary | 24 | 20 | 0.8333 | 0.8604 | 0.9792 | 0.9732 | 3.4046 |
| stress/severe | hgb_v3_dino_unary | 24 | 23 | 0.9583 | 0.9854 | 0.9838 | 0.9875 | 3.3965 |
