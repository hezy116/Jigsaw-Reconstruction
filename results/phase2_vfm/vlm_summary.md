# Step 5 Uncertainty-Gated DeepSeek VLM Summary

- Total hard puzzles evaluated: **96**
- Triggered VLM calls: **38/96** (39.6%)
- Pre-VLM exact: **68** | Post-VLM exact: **68**
- Pre-VLM placement: **0.8549** | Post-VLM placement: **0.8575**

| suite | n | triggered | pre_exact | post_exact | pre_placement | post_placement | mean_latency_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gap_ladder/gap_12 | 24 | 18 | 12 | 13 | 0.7665 | 0.7439 | 4.1256 |
| gap_ladder/gap_8 | 24 | 9 | 17 | 16 | 0.8585 | 0.8672 | 2.086 |
| piece_drift | 24 | 8 | 17 | 17 | 0.8507 | 0.875 | 1.8259 |
| stress/severe | 24 | 3 | 22 | 22 | 0.9438 | 0.9438 | 0.6867 |
