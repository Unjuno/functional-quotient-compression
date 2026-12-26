# MA-1079 AM-02 · Matched native probes

**D · FAIL.** Both native controls cleared the preregistered accuracy floor. The orthogonal view missed the paired quality, incremental accuracy and generator-speed criteria on both panels. This is a separate, narrower deployment regime than the first [NOT ESTABLISHED result](../RESULTS.md).

## H · Hypothesis

At identical spectrum-specific native probes, the orthogonal output-channel view must retain native utility and beat the best simple open-list compressor at comparable bytes by at least half a percentage point. The [joint gate](PROTOCOL.json) also requires low kernel distortion, meaningful storage savings and generation speed. [Freeze](FREEZE.json) · [Detailed results and clocks](TABLES.md) · [Offline comparison](EXPLORER.html).

## T · Facts

The same frozen DOFA ViT-B/16, the same serialized compression files and the same training and validation places were used. The projection calibration did not use target centers 705, 443 or 865 nm. Here a supervised readout for each new nine-band list can see the matching native spectra from training places. Development chose 0.001 regularization for both probes. Each seed 107961–107963 used 1,760 training samples per list for both the two-head and pooled-head arms.

There were 461 additional locations on C and 481 on D in 97 and 92 half-degree cells. Neither panel reused a primary image. The nearest original test locations were 2.001 and 2.029 km away. C and D had no cells in common, but shared 82 and 73 cells respectively with earlier test panels. The minimum distances to sampled training or development locations were 8.55 and 9.19 km. Nine categories were represented on each. Pasture was absent, and the ten-class macro F1 assigns it zero. There are few permanent crops, particularly on C.

| Generator | Complete bytes | C accuracy | D accuracy | C macro F1 | D macro F1 | Generation ms C / D |
|---|---:|---:|---:|---:|---:|---:|
| Native DOFA | 444,775,254 | .81345 | .79418 | .68669 | .69387 | 22.03 / 22.59 |
| Rank 8 | 349,621,198 | .68185 | .77131 | .59179 | .66231 | 8.61 / 8.17 |
| Rank 11 | 351,982,074 | .80622 | .78101 | .68313 | .67884 | 7.06 / 9.20 |
| Free channel map | 351,984,694 | .80911 | .78794 | .68534 | .68218 | 26.15 / 23.76 |
| Orthogonal view | 351,984,694 | .70860 | .77893 | .61542 | .67487 | 25.92 / 24.71 |
| Rank 16 | 355,916,830 | .81851 | .77685 | .69016 | .67475 | 10.91 / 8.44 |
| Compiled pair | 354,518,726 | .81345 | .79418 | .68669 | .69387 | .01 / .01 |

The free map uses identical storage and dense MACs. Mirror minus free-map accuracy was −10.05 points on C (95% paired geographic interval −13.39 to −6.28) and −0.90 on D (−3.17 to +1.37). This uses 2,000 resamples of cells averaged over the three seeds. The intervals are descriptive after comparison to the strongest simple method. The worst seed accuracy gaps versus native were −11.93 and −2.08 points. The worst macro F1 gaps were −.0830 and −.0279. See the [fixed decisions](runs/DECISION.json).

The view reduced generator storage from 104,419,032 to 11,628,472 B and overall storage by 20.86%. Its filter error improved over rank 8 on both lists but trailed the free map and rank 11. Generating a nine-band view took 1.474 billion MACs versus 0.313 billion for native and 0.106 billion for rank 11. Median batch times on C/D were 446/640 ms for the view and 441/609 ms for native. The orthogonal structure missed a required 1.10× generation speedup with ratios 0.85× and 0.91×. The fixed catalog was exact at a cost of 14,162,504 B for C and D together, with 0.121 s offline generation. Timing is on three CPU threads. The audit took 398.43 s, plus the separately recorded [development](runs/DEVELOPMENT.json). There were no gradient updates.

### Readout comparison

The two paid readouts and dispatch cost 62,206 B. Pooling both training spectra into one classifier costs 31,237 B. Native matched versus pooled accuracy was .81345 versus .81128 on C and .79418 versus .75468 on D. For the orthogonal view the corresponding values were .70860 versus .78163 and .77893 versus .73597. A pooled probe helped the view on C and hurt it on D. The original source readout had native accuracy .57556 and .57588 on the same locations, with different probe seeds. [All 180 measurements](RESULTS_CORE.csv).

## Interpretation

The extra orthogonal branch supplies some filter fidelity over the smaller rank-8 model. An ordinary map can exploit the same parameter budget more effectively, especially on C, and rank 11 generates more quickly. A small private readout can matter far more than its byte share. The fitted spectrum and the residual filter error both affect its usefulness.

## C · Counter-hypothesis

The final affine projection can be compressed by fitting the task-relevant output subspace directly. The orthogonality constraint may impair alignment of the 705 nm kernel. On C, relative error for this band was .2482 for the view, .1565 for the free map and .1541 for rank 11. A different structured basis or a small paid exception could account for the gap. A separate [diagnosis](../residual/PROTOCOL.json) was specified after observing C.

## U · Limits and verification

This tests a fixed compressor and supervised calibration on a known pair of configurations. No new sensor, independent region-wide replication, 224-pixel benchmark or capacity test. New sites remain within the original geographic distribution. [Verification](VERIFICATION.json) checked the original inference files and recreated 13 new files byte-for-byte. The official and reloaded native patch and pooled outputs on the checked batches were identical for both lists. All 180 scored rows and both cluster bootstraps were verified, with maximum metric discrepancy below 3.34 × 10⁻¹⁶. Twenty cached feature files were hashed, and the first and last batches of each were replayed. Seven tests passed. Timing summary recomputation verified 600 raw measurements.
