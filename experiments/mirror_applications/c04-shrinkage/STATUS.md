# C04 | Cross-plant forecasts
H — Validation-selected rank-one shrinkage improves MAE by 0.5% over shared two-direction, fixed quarter shrinkage and validation-selected dense shrinkage while saving 75% vs dense shrinkage.

T — [1230011, 1230012, 1230013]. Three resamples of the same tasks. Means across seeds.

| method | MAE | within tolerance of full / 84 | bytes | batch µs | Pareto |
|---|---:|---:|---:|---:|---|
| base | 0.812894 | 72.67 | 9472 | 41.44 | True |
| base_dense | 0.815057 | 77.00 | 783952 | 243.41 | False |
| dense_one | 0.936936 | 84.00 | 802724 | 330.35 | False |
| dense_quarter | 0.815229 | 77.67 | 802724 | 383.22 | False |
| dense_val | 0.813049 | 78.67 | 803056 | 361.41 | False |
| full | 0.936936 | 84.00 | 774400 | 44.56 | False |
| random | 0.813182 | 72.33 | 28576 | 177.17 | False |
| rank_one | 0.871813 | 75.33 | 68900 | 403.21 | False |
| rank_quarter | 0.816751 | 76.67 | 68900 | 374.26 | False |
| rank_val | 0.820915 | 74.33 | 69232 | 353.20 | False |
| ridge1000 | 0.863175 | 68.33 | 774400 | 45.27 | False |
| shared | 0.814113 | 73.33 | 28576 | 166.12 | False |

Selected rank-one counts for 0, .125, .25, .5, 1 by seed [(1230011, '[42, 7, 13, 10, 12]'), (1230012, '[42, 5, 13, 13, 11]'), (1230013, '[40, 6, 11, 14, 13]')].

D — FAIL. 0/3 gate wins.

C — Constraining the deviation from the shared predictor may regularize short, overlapping calibration histories. Dense local fitting is no oracle.

U — New plants, longer histories and causal effects of temporal drift.
