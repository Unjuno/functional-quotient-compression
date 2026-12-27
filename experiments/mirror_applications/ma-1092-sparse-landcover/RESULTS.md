# MA-1092 • FAIL

## H — Hypothesis
Task-specific rotations preserve sparse land-cover classification within .01 macro F1 of independent probes while reducing the serialized cost of adding three tasks and preserving old predictions.

## T — Facts
PA345/350, protocol 4d6eb554, freeze b453c7e9. EuroSAT, eight bands, DOFA. Base uses 40 images per class. New tasks use 4 or 16 per class, seeds 92/192/292/392/492. Spatial evaluation on 400 held sites, 40 per class, nearest training distance 10.52 km. Predictions on both existing tasks were unchanged after expansion. Equal mean over three new binary tasks, two budgets and five support draws.

| Method | 4-shot | 16-shot | Mean | Increment bytes |
|---|---:|---:|---:|---:|
| Independent | .82850 | .86761 | .84806 | 9628 |
| Gate | .62807 | .69435 | .66121 | 5012 |
| Rank-one update | .81866 | .85199 | .83532 | 9832 |
| View | .68012 | .73361 | .70686 | 5012 |
| Wrong View | .36974 | .35844 | .36409 | 5012 |

View total 444730932 bytes vs independent 444735484. The shared encoder took 8.693 s on CPU for 400 images at 17 tokens each. View took .128 and .175 s on average for 240 incremental updates per budget, with .00241 s for the head pass. Fitting excludes original tasks. The centroid needs no updates.

## D — Interpretation
FAIL. View improves over matched gate and incorrect addressing, but loses .14119 F1 to independent probes. Halving incremental storage had little impact on full deployment. Exact retention follows directly from freezing the shared classifier and old addresses.

## C — Counter-hypothesis
The base vector constrains useful directions and pair norms. Conventional precision reduction may be sufficient for the storage goal. Post-result diagnostic ae4425ce reproduced the original independent head hashes and reserialized only the classifiers at FP16. No prediction changed across 4000 evaluations. Increment 5014 bytes vs 5012 View. Complete FP16 head package 14754 bytes vs 17884 View. This is a replay on scored data.

## U — Unresolved
Two fixed base tasks and known task identity. No cross-sensor replication, co-located AlphaEarth comparison, ten-way classification, near-convergence or capacity claim. The rank-one update applies to the scalar decision layer only.
