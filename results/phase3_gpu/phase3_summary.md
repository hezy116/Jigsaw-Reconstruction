# Phase 3 GPU Summary

| suite | method | n | exact | exact_rate | placement | neighbor_h | neighbor_v |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clean_4domain | hgb_v4_gpu_full | 72 | 69 | 0.9583 | 0.9842 | 0.9937 | 0.9976 |
| clean_4domain | seamnet_only_hybrid | 72 | 64 | 0.8889 | 0.928 | 0.9804 | 0.9883 |
| gap_ladder/gap_0 | hgb_v4_gpu_full | 24 | 23 | 0.9583 | 0.9974 | 0.996 | 0.9969 |
| gap_ladder/gap_0 | seamnet_only_hybrid | 24 | 20 | 0.8333 | 0.9132 | 0.9821 | 0.9906 |
| gap_ladder/gap_12 | hgb_v4_gpu_full | 24 | 12 | 0.5 | 0.7361 | 0.8294 | 0.8135 |
| gap_ladder/gap_12 | seamnet_only_hybrid | 24 | 5 | 0.2083 | 0.4514 | 0.5962 | 0.6271 |
| gap_ladder/gap_2 | hgb_v4_gpu_full | 24 | 22 | 0.9167 | 0.9965 | 0.995 | 0.9958 |
| gap_ladder/gap_2 | seamnet_only_hybrid | 24 | 19 | 0.7917 | 0.862 | 0.9653 | 0.9719 |
| gap_ladder/gap_4 | hgb_v4_gpu_full | 24 | 19 | 0.7917 | 0.9505 | 0.9563 | 0.9531 |
| gap_ladder/gap_4 | seamnet_only_hybrid | 24 | 16 | 0.6667 | 0.8073 | 0.8978 | 0.9188 |
| gap_ladder/gap_8 | hgb_v4_gpu_full | 24 | 16 | 0.6667 | 0.8767 | 0.8938 | 0.8792 |
| gap_ladder/gap_8 | seamnet_only_hybrid | 24 | 10 | 0.4167 | 0.6623 | 0.7758 | 0.7854 |
| jitter_crop | hgb_v4_gpu_full | 16 | 16 | 1.0 | 1.0 | 1.0 | 1.0 |
| jitter_crop | seamnet_only_hybrid | 16 | 14 | 0.875 | 0.9271 | 0.9866 | 0.9828 |
| piece_drift | hgb_v4_gpu_full | 24 | 16 | 0.6667 | 0.8637 | 0.9325 | 0.9375 |
| piece_drift | seamnet_only_hybrid | 24 | 14 | 0.5833 | 0.8255 | 0.9187 | 0.926 |
| stress/severe | hgb_v4_gpu_full | 24 | 20 | 0.8333 | 0.9438 | 0.9796 | 0.9887 |
| stress/severe | seamnet_only_hybrid | 24 | 16 | 0.6667 | 0.8674 | 0.9082 | 0.8952 |
