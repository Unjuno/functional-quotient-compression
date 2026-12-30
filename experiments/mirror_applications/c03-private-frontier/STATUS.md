# C03 | Cross-plant forecasts
H — Four shared delta directions plus one private rank restore held-out 24h MAE within 2% of full, beat private rank two and shared alone by 1% at fewer bytes than private rank two.

T — [1220011, 1220012, 1220013]. Three resamples of the same tasks. Means across seeds.

| method | MAE | within tolerance of full / 84 | bytes | batch µs | Pareto |
|---|---:|---:|---:|---:|---|
| 0+0 | 1.063293 | 75.67 | 9472 | 36.31 | True |
| 0+1 | 1.145298 | 76.00 | 49792 | 145.56 | False |
| 0+2 | 1.169342 | 79.00 | 90112 | 149.20 | False |
| 0+4 | 1.184187 | 82.00 | 170752 | 146.23 | False |
| 2+0 | 1.044794 | 82.33 | 28576 | 125.40 | True |
| 2+1 | 1.143656 | 77.33 | 68896 | 351.72 | False |
| 2+2 | 1.168384 | 80.00 | 109216 | 350.43 | False |
| 2+4 | 1.184704 | 82.33 | 189856 | 335.85 | False |
| 4+0 | 1.046226 | 82.33 | 47680 | 134.33 | False |
| 4+1 | 1.144281 | 77.67 | 88000 | 294.55 | False |
| 4+2 | 1.168899 | 79.67 | 128320 | 297.97 | False |
| 4+4 | 1.185012 | 81.67 | 208960 | 328.40 | False |
| 8+0 | 1.050934 | 81.00 | 85888 | 149.18 | False |
| 8+1 | 1.144294 | 78.33 | 126208 | 369.67 | False |
| 8+2 | 1.168584 | 80.67 | 166528 | 312.46 | False |
| 8+4 | 1.184759 | 82.00 | 247168 | 336.62 | False |
| full | 1.220578 | 84.00 | 774400 | 40.72 | False |
| half | 1.220581 | 84.00 | 387328 | 39.75 | False |
| int8 | 1.220884 | 84.00 | 194128 | 87.31 | False |
| random+1 | 1.152858 | 75.33 | 88000 | 339.15 | False |

D — FAIL. 0/3 gate wins.

C — Constraining the deviation from the shared predictor may regularize short, overlapping calibration histories. Dense local fitting is no oracle.

U — New plants, longer histories and causal effects of temporal drift.
