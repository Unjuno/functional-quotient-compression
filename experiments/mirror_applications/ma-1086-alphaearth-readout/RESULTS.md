# MA-1086 • PROMISING under the partial gate

## H — Hypothesis
Task and region coordinates recover four AlphaEarth map classifiers in two regions with higher spatial holdout macro F1 than the strongest control and a smaller head than eight private probes.

## T — Facts
PA350. Protocol 86005823, freeze c2be0aff. 512 development and 512 evaluation cells, 16 archive ranges each, disjoint with centers over 1 km apart across splits. Each predicts four indicators above training medians. Seeds 86/186/286. 150 updates per fitted head. Full table in RESULTS_CORE.csv.

| Method | F1 | Head bytes | Total bytes |
|---|---:|---:|---:|
| Independent tasks | .67967 | 1952 | 137368 |
| Private task-region | .68946 | 3000 | 138416 |
| Rank three | .71016 | 1808 | 137224 |
| Gate | .64372 | 2016 | 137432 |
| Task rotations | .67958 | 1760 | 137176 |
| View | .68080 | 2016 | 137432 |
| Flipped region | .64332 | 2024 | 137440 |

Cached field extraction took 1.978 s. Reading the 135416-byte inference index and deriving regions took .032 ms per 512 cells. View took 1.157 ms per batch vs .038 ms for rank three. View evaluates 32 pair rotations per task per cell and four 64D dot products. Rank three requires 204 dense MACs per cell. The implementation recomputes rotations, no kernel optimization.

## D — Interpretation
PROMISING by the predeclared partial rule only. View saved 32.8% head bytes vs private, 0.71% including index, with lower quality. Rank three dominated View on storage, measured head time and quality. No Mirror-specific Pareto gain. View beat independent tasks on only fys. Its small average advantage changed sign across seeds and when deleting one evaluation range. All three seeds and every single-range deletion favored rank three over View and View over flipped region.

## C — Counter-hypothesis
A common low-dimensional basis can exploit correlated indicators. Wrong-region degradation may reflect reliance on location-specific calibration. Dropping region altogether cost only .00122 F1 on average and the sign varied by seed.

## U — Unresolved
One year, two geographic bands, spatially clustered archive ranges, overlapping windows within splits. Administrative indicators may incorporate environmental inputs. No temporal or causal claim. No independent-function count, optimized latency or dense archive compression claim.
