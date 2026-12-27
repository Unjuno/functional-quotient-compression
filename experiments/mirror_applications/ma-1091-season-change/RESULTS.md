# MA-1091 • NOT ESTABLISHED

## H — Hypothesis
Ordered quarter rotations on joint Prithvi time features improve held-region annual change F1 by .02 over every control without raising seasonal false positives by more than one percentage point relative to native.

## T — Facts
PA347, PA348. Protocol 893470b8, freeze ac6bffb6. Trained on 3040 pairs at 207 windows (AVIRIS fold 4 shard 0, used in prior work). Held fold 1 shard 1 supplied 201 windows across 54 distinct blocks. Evaluated 2704 cross-year pairs including 542 positives. The seasonal negative subset comprised 1296 unchanged cross-year and 198 same-year pairs. Seeds 91/191/291, 80 full-batch updates each. Dates from the same window recur across pairs.

| Method | Change F1 | Seasonal false positives | Head bytes | Total bytes |
|---|---:|---:|---:|---:|
| Native | .26963 | 36.14% | 2636 | 23180748 |
| Pair gain | .26243 | 29.76% | 4228 | 23182340 |
| Quarter View | .25547 | 30.43% | 4228 | 23182340 |
| Private | .23931 | 23.56% | 14224 | 23192336 |
| Calendar only | .26863 | 32.93% | 216 | 216 |

Encoder took 2.599 s on CPU for 2902 pairs at nine tokens per pair. Average View head batch time 2.73 ms vs 1.60 ms native. The same-year false positive rate was 24.75% View, 30.64% native and 15.82% gain. Each single-block deletion preserved the View deficit against native and gain. The always-positive baseline scored .33395 F1 at 100% false positives.

## D — Interpretation
NOT ESTABLISHED. Native missed the predeclared support floor. The gain control has equal storage, higher F1 and lower seasonal false positive rate than View. The decline in false positives vs native cannot establish improved seasonal discrimination when F1 also falls.

## C — Counter-hypothesis
Seasonal adjustments may change positive prediction frequency. Calendar alone nearly matches native F1. Observation schedules, crop rotation and annual label thresholds may dominate true changes. No test-time threshold selection was performed.

## U — Unresolved
This is a 600 m grid localization proxy. Annual labels cannot verify same-year stability or localize events within windows. Full event masks, instrument-native channels, independent seasonal ground truth and matched-recall comparisons remain open.
