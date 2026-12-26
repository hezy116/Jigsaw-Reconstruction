# Phase 1 v2 Evaluation Summary

## Overall by Suite & Method

| suite | method | n | exact | exact_rate | placement | neighbor_h | neighbor_v | runtime_med |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean_4domain | hgb_v2_art_transfer | 72 | 69 | 0.9583 | 0.9845 | 0.9943 | 0.9981 | 1.0909 |
| clean_4domain | hgb_v2_bb | 72 | 70 | 0.9722 | 0.9978 | 0.9968 | 0.9972 | 0.4705 |
| clean_4domain | hgb_v2_hybrid | 72 | 70 | 0.9722 | 0.9984 | 0.9975 | 0.9979 | 1.165 |
| clean_4domain | irls_lp | 72 | 33 | 0.4583 | 0.5666 | 0.685 | 0.6626 | 0.2197 |
| clean_4domain | learned_v1 | 72 | 63 | 0.875 | 0.9472 | 0.9684 | 0.9723 | 0.1347 |
| clean_4domain | mgc_bb | 72 | 58 | 0.8056 | 0.8321 | 0.9527 | 0.9737 | 0.0952 |
| clean_4domain | mgc_portfolio_v2 | 72 | 66 | 0.9167 | 0.9555 | 0.989 | 0.9932 | 0.1106 |
| gap_ladder/gap_0 | hgb_v2_bb | 24 | 23 | 0.9583 | 0.9965 | 0.995 | 0.9958 | 0.4681 |
| gap_ladder/gap_0 | hgb_v2_hybrid | 24 | 23 | 0.9583 | 0.9983 | 0.997 | 0.9979 | 1.1783 |
| gap_ladder/gap_0 | irls_lp | 24 | 11 | 0.4583 | 0.6207 | 0.6925 | 0.6885 | 0.2213 |
| gap_ladder/gap_0 | learned_v1 | 24 | 21 | 0.875 | 0.9453 | 0.9613 | 0.9708 | 0.132 |
| gap_ladder/gap_0 | mgc_portfolio_v2 | 24 | 23 | 0.9583 | 0.9983 | 0.997 | 0.9979 | 0.0998 |
| gap_ladder/gap_12 | hgb_v2_bb | 24 | 5 | 0.2083 | 0.572 | 0.6875 | 0.6677 | 0.4111 |
| gap_ladder/gap_12 | hgb_v2_hybrid | 24 | 7 | 0.2917 | 0.3976 | 0.75 | 0.7625 | 1.9807 |
| gap_ladder/gap_12 | irls_lp | 24 | 0 | 0.0 | 0.0538 | 0.1607 | 0.1604 | 0.2498 |
| gap_ladder/gap_12 | learned_v1 | 24 | 3 | 0.125 | 0.2943 | 0.498 | 0.499 | 0.1244 |
| gap_ladder/gap_12 | mgc_portfolio_v2 | 24 | 0 | 0.0 | 0.1285 | 0.3889 | 0.3729 | 0.5381 |
| gap_ladder/gap_2 | hgb_v2_bb | 24 | 21 | 0.875 | 0.9549 | 0.9841 | 0.9833 | 0.4589 |
| gap_ladder/gap_2 | hgb_v2_hybrid | 24 | 24 | 1.0 | 1.0 | 1.0 | 1.0 | 1.5687 |
| gap_ladder/gap_2 | irls_lp | 24 | 0 | 0.0 | 0.0885 | 0.2312 | 0.2406 | 0.2542 |
| gap_ladder/gap_2 | learned_v1 | 24 | 18 | 0.75 | 0.8759 | 0.9236 | 0.9344 | 0.1293 |
| gap_ladder/gap_2 | mgc_portfolio_v2 | 24 | 14 | 0.5833 | 0.8359 | 0.8998 | 0.9062 | 0.5991 |
| gap_ladder/gap_4 | hgb_v2_bb | 24 | 18 | 0.75 | 0.8455 | 0.9097 | 0.9156 | 0.4544 |
| gap_ladder/gap_4 | hgb_v2_hybrid | 24 | 19 | 0.7917 | 0.8646 | 0.9603 | 0.9562 | 1.6346 |
| gap_ladder/gap_4 | irls_lp | 24 | 0 | 0.0 | 0.0304 | 0.2123 | 0.2458 | 0.2453 |
| gap_ladder/gap_4 | learned_v1 | 24 | 12 | 0.5 | 0.6884 | 0.8016 | 0.8042 | 0.1291 |
| gap_ladder/gap_4 | mgc_portfolio_v2 | 24 | 2 | 0.0833 | 0.4575 | 0.6627 | 0.676 | 0.5899 |
| gap_ladder/gap_8 | hgb_v2_bb | 24 | 11 | 0.4583 | 0.678 | 0.8185 | 0.8094 | 0.428 |
| gap_ladder/gap_8 | hgb_v2_hybrid | 24 | 14 | 0.5833 | 0.7352 | 0.872 | 0.8802 | 1.7976 |
| gap_ladder/gap_8 | irls_lp | 24 | 0 | 0.0 | 0.053 | 0.2073 | 0.2062 | 0.2528 |
| gap_ladder/gap_8 | learned_v1 | 24 | 5 | 0.2083 | 0.4306 | 0.631 | 0.6479 | 0.1275 |
| gap_ladder/gap_8 | mgc_portfolio_v2 | 24 | 0 | 0.0 | 0.1623 | 0.494 | 0.4604 | 0.573 |
| jitter_crop | hgb_v2_bb | 16 | 15 | 0.9375 | 0.9974 | 0.9955 | 0.9969 | 0.4904 |
| jitter_crop | hgb_v2_hybrid | 16 | 16 | 1.0 | 1.0 | 1.0 | 1.0 | 1.644 |
| jitter_crop | learned_v1 | 16 | 12 | 0.75 | 0.8711 | 0.9122 | 0.9188 | 0.1334 |
| jitter_crop | mgc_portfolio_v2 | 16 | 9 | 0.5625 | 0.875 | 0.9211 | 0.9312 | 0.629 |
| original69 | irls_lp | 69 | 36 | 0.5217 | 0.6078 | 0.7523 | 0.7355 | 0.1991 |
| original69 | mgc_bb | 69 | 42 | 0.6087 | 0.6357 | 0.9121 | 0.9304 | 0.0999 |
| original69 | mgc_portfolio_v2 | 69 | 64 | 0.9275 | 0.9275 | 0.9842 | 0.9875 | 0.1005 |
| piece_drift | hgb_v2_bb | 24 | 14 | 0.5833 | 0.737 | 0.8829 | 0.8927 | 0.4661 |
| piece_drift | hgb_v2_hybrid | 24 | 15 | 0.625 | 0.7326 | 0.9216 | 0.9312 | 1.8594 |
| piece_drift | irls_lp | 24 | 0 | 0.0 | 0.0391 | 0.1696 | 0.1677 | 0.2503 |
| piece_drift | learned_v1 | 24 | 4 | 0.1667 | 0.4062 | 0.6558 | 0.6625 | 0.138 |
| piece_drift | mgc_bb | 24 | 0 | 0.0 | 0.053 | 0.4544 | 0.475 | 0.0955 |
| piece_drift | mgc_portfolio_v2 | 24 | 0 | 0.0 | 0.0929 | 0.4534 | 0.474 | 0.616 |
| shred_strip | hgb_v2_bb | 32 | 31 | 0.9688 | 0.9688 | 0.9979 | 0.5 | 0.3199 |
| shred_strip | hgb_v2_hybrid | 32 | 31 | 0.9688 | 0.9688 | 0.9979 | 0.5 | 0.4374 |
| shred_strip | mgc_bb | 32 | 25 | 0.7812 | 0.7812 | 0.9661 | 0.4583 | 0.0521 |
| stress/severe | hgb_v2_bb | 24 | 17 | 0.7083 | 0.9123 | 0.9403 | 0.9466 | 0.5638 |
| stress/severe | hgb_v2_hybrid | 24 | 20 | 0.8333 | 0.8677 | 0.9838 | 0.9768 | 1.7911 |
| stress/severe | irls_lp | 24 | 0 | 0.0 | 0.0507 | 0.2266 | 0.255 | 0.2746 |
| stress/severe | learned_v1 | 24 | 8 | 0.3333 | 0.5281 | 0.7634 | 0.7307 | 0.156 |
| stress/severe | mgc_bb | 24 | 1 | 0.0417 | 0.0858 | 0.5193 | 0.4857 | 0.1136 |
| stress/severe | mgc_portfolio_v2 | 24 | 2 | 0.0833 | 0.1339 | 0.5672 | 0.5083 | 0.6245 |

## Clean 4-Domain Breakdown

| domain | method | n | exact | placement |
| --- | --- | --- | --- | --- |
| architecture | hgb_v2_art_transfer | 18 | 16 | 0.9935 |
| architecture | hgb_v2_bb | 18 | 16 | 0.9912 |
| architecture | hgb_v2_hybrid | 18 | 16 | 0.9935 |
| architecture | irls_lp | 18 | 6 | 0.45 |
| architecture | learned_v1 | 18 | 12 | 0.8252 |
| architecture | mgc_bb | 18 | 15 | 0.9394 |
| architecture | mgc_portfolio_v2 | 18 | 15 | 0.9394 |
| art | hgb_v2_art_transfer | 18 | 18 | 1.0 |
| art | hgb_v2_bb | 18 | 18 | 1.0 |
| art | hgb_v2_hybrid | 18 | 18 | 1.0 |
| art | irls_lp | 18 | 8 | 0.5081 |
| art | learned_v1 | 18 | 18 | 1.0 |
| art | mgc_bb | 18 | 9 | 0.5 |
| art | mgc_portfolio_v2 | 18 | 17 | 0.9444 |
| document | hgb_v2_art_transfer | 18 | 18 | 1.0 |
| document | hgb_v2_bb | 18 | 18 | 1.0 |
| document | hgb_v2_hybrid | 18 | 18 | 1.0 |
| document | irls_lp | 18 | 9 | 0.6669 |
| document | learned_v1 | 18 | 18 | 1.0 |
| document | mgc_bb | 18 | 16 | 0.8889 |
| document | mgc_portfolio_v2 | 18 | 17 | 0.9938 |
| natural | hgb_v2_art_transfer | 18 | 17 | 0.9444 |
| natural | hgb_v2_bb | 18 | 18 | 1.0 |
| natural | hgb_v2_hybrid | 18 | 18 | 1.0 |
| natural | irls_lp | 18 | 10 | 0.6414 |
| natural | learned_v1 | 18 | 15 | 0.9637 |
| natural | mgc_bb | 18 | 18 | 1.0 |
| natural | mgc_portfolio_v2 | 18 | 17 | 0.9444 |

## Stress Severe Breakdown by Size

| size | method | n | exact | placement |
| --- | --- | --- | --- | --- |
| 4x5 | hgb_v2_bb | 8 | 8 | 1.0 |
| 4x5 | hgb_v2_hybrid | 8 | 8 | 1.0 |
| 4x5 | irls_lp | 8 | 0 | 0.0875 |
| 4x5 | learned_v1 | 8 | 6 | 0.75 |
| 4x5 | mgc_bb | 8 | 1 | 0.1875 |
| 4x5 | mgc_portfolio_v2 | 8 | 2 | 0.3125 |
| 6x8 | hgb_v2_bb | 8 | 6 | 0.9323 |
| 6x8 | hgb_v2_hybrid | 8 | 7 | 0.875 |
| 6x8 | irls_lp | 8 | 0 | 0.0365 |
| 6x8 | learned_v1 | 8 | 2 | 0.4688 |
| 6x8 | mgc_bb | 8 | 0 | 0.0417 |
| 6x8 | mgc_portfolio_v2 | 8 | 0 | 0.0625 |
| 8x10 | hgb_v2_bb | 8 | 3 | 0.8047 |
| 8x10 | hgb_v2_hybrid | 8 | 5 | 0.7281 |
| 8x10 | irls_lp | 8 | 0 | 0.0281 |
| 8x10 | learned_v1 | 8 | 0 | 0.3656 |
| 8x10 | mgc_bb | 8 | 0 | 0.0281 |
| 8x10 | mgc_portfolio_v2 | 8 | 0 | 0.0266 |

## Uncertainty Calibration (hgb_v2_hybrid, n=288)
- Failure AUROC (pointer_viol_rate): **0.9436**
- Failure AUROC (mutual_viol_rate): **0.9413**
