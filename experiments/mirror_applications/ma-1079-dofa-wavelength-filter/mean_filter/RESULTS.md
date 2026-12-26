# MA-1079 AM-04 · An ordinary spatial mean preserves the DOFA output

**D · PROMISING for the mean-preserving rank-8 alternative. FAIL for the additional orthogonal parameterization.** All seven ordinary gates were met on both configurations. The stronger PASS requirement missed a positive lower confidence limit on one. [Preregistered hypotheses](PROTOCOL.json) · [Freeze](FREEZE.json) · [Tables](TABLES.md) · [Japanese offline comparison](EXPLORER.html).

## H · Hypotheses

1. A small affine map preserving each kernel's spatial mean should retain native accuracy, improve feature fidelity over rank 8 and a matched checkerboard projection, and cost less than an extra rank.
2. Keeping that mean, an orthogonal channel transform should improve mean accuracy by at least 0.5 points over both the free channel map and rank 11 on both configurations. The first claim alone supplies no evidence for the second.

## T · Facts

After the retrospective [705 nm diagnosis](../residual/RESULTS.md), the new projection and thresholds were committed before the additional location set was opened. The C and D spectra and three classifier pairs were inherited from [AM-02](../matched/RESULTS.md), including the original training-place supervision. There were zero new training examples and no gradient updates. The paid spatial map was constructed analytically from the frozen generator parameters. It needs neither the original affine decoder nor a list-specific kernel at inference. An equal-size checkerboard direction, rank 9, rank 11, both channel maps and the exact two-configuration catalog are all measured.

The same **455 previously unused images** in 139 half-degree cells served both nine-band configurations. The closest training or development location was 5.729 km away and the closest earlier test location was 1.013 km away. No repeated IDs. There were nine observed classes, with no pasture. The macro F1 denominator is always ten. Of 139 cells, 132 contained earlier test locations. Paired resampling uses 2,000 geographic cell draws and averages the three inherited probes.

| Generator | Total B | C accuracy | D accuracy | C agreement | D agreement | C feature error | D feature error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 444,775,254 | .84542 | .86300 | 1 | 1 | 0 | 0 |
| Rank 8 | 349,621,198 | .70916 | .83443 | .81026 | .89744 | .11516 | .06234 |
| Rank 8 + checkerboard | 350,017,734 | .70916 | .83443 | .81026 | .89744 | .11516 | .06234 |
| **Rank 8 + mean** | **350,017,734** | **.84322** | **.86227** | **.98535** | **.99487** | **.00610** | **.00327** |
| Rank 9 | 350,408,146 | .80000 | .85934 | .91502 | .96044 | .07693 | .03876 |
| Rank 11 | 351,982,074 | .83297 | .86007 | .95311 | .96484 | .05665 | .03566 |
| Orthogonal + mean | 352,381,238 | .84396 | .86154 | .99560 | .99707 | .00381 | .00235 |
| Free map + mean | 352,381,238 | .84542 | .86447 | .99780 | .99780 | .00188 | .00164 |
| Compiled pair | 354,518,726 | .84542 | .86300 | 1 | 1 | 0 | 0 |

The rank-8 mean generator adds 396,536 B to plain rank 8, for a 9,661,512 B generator compared with 104,419,032 B native. Trunk, normalization, head pair and dispatch add 340,356,222 B to each generator. The total is 94,757,520 B smaller than native (21.30%) and 390,412 B smaller than rank 9. A direct replacement of one full filter in the earlier experiment cost 786,680 B. These are actual serialized sizes.

Relative to rank 8, preserving the mean gains 13.41 points of accuracy on C (95% interval +9.70 to +17.73) and 2.78 on D (−2.95 to +10.78). The latter crosses zero, so the ordinary method misses PASS. Compared with native, mean accuracy gaps are −0.22 and −0.07 points. This is a comparison of point estimates under the declared thresholds, not a formal equivalence result. Orthogonal plus mean minus free map plus mean is −0.15 points on C and −0.29 on D. Both miss the required incremental advantage. [All decisions](runs/DECISION.json).

### CPU trade-off

The generator uses 101,713,920 main MACs per list versus 313,156,608 native. Generation medians are 17.56 / 16.62 ms compared with 22.49 / 31.23 ms native on C / D. Rank 8 without the extra output reconstruction is faster at 8.38 / 10.10 ms. Batch-of-16 medians are 443.08 / 500.67 ms for rank 8 plus mean and 456.86 / 474.19 ms native. There is no uniform end-to-end speedup. The audit took 436.39 seconds, with distinct generation and batch traces. [Per-seed costs and scores](RESULTS_CORE.csv) · [Raw observations](runs/AUDIT.json).

## Interpretation

A constant patch component can dominate the useful feature response even when it accounts for a limited share of total filter error. On C, rank 11 reconstructs kernels more closely than rank 8 plus mean yet gives larger feature distortion. Restoring the physical mean helps all three parameterizations. This suggests measuring activation or feature fidelity alongside the Frobenius norm when designing the storage budget.

## C · Counter-hypothesis

Adjacent pixels are highly correlated in these delivered patches. A simple protected spatial average may be sufficient for these images, normalization and trained readouts. The checkerboard test shows direction sensitivity but does not compare every low-spatial-frequency direction. Familiar configurations and regional similarity remain possible explanations of the observed transfer.

## U · Limits and verification

The data do not establish different-sensor generalization, an independent geographic world, quality on the missing class, or an optimized GPU speedup. [Verification](VERIFICATION.json) checked 11 generator files, regenerating the five new ones exactly. The maximum absolute projected-channel discrepancy was 2.97 × 10⁻⁹ or less. All 22 cached feature hashes passed. The first and last batch of each replayed exactly. Independent metrics on 66 rows differed by at most 2.23 × 10⁻¹⁶. All 660 timed calls were re-aggregated. Eight tests and the offline viewer checks at 390 and 1280 pixels passed.
