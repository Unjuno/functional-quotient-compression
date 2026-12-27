# MA-1095 | NOT ESTABLISHED

## H · Hypothesis
Quarter rotations improve transfer over the strongest simple control by 0.01 site F1 in both directions on each trunk while remaining Pareto efficient.

## T · Facts
Frozen DOFA B16 and Prithvi Tiny TL used a common center crop. Trained on 308 S30 or 77 L30 observations outside 2020. Evaluated the other sensor on disjoint towers and zones in 2020. Seeds 95, 195 and 295 repeat head fitting on the same observations. Thresholds depend on source median GPP. Compare methods within target only. The development repair reproduced all 24 prediction and size records before fresh head evaluation.

|Target|Trunk|Native|Gate|View|Wrong quarter|View bytes|CPU seconds|
|---|---|---:|---:|---:|---:|---:|---:|
|L30 (20, 7 towers)|DOFA|.3571|.3571|.3571|.4048|444706800|.24776|
|L30|Prithvi|.4524|.4683|.4762|.4762|23157832|.02490|
|S30 (108, 14 towers)|DOFA|.4968|.5583|.5553|.4321|444706800|1.32630|
|S30|Prithvi|.5019|.4803|.4531|.5208|23157832|.13299|

Measured full serialized encoder plus probe. Seconds sum shared encoder timing and mean probe timing for the target set, excluding file IO. Compute proxy is ten token positions per input. Fit time includes native training for LoRA and the original fits for swapped controls. See RESULTS_CORE.csv for bias, rank one and wavelength substitution.

## D · Interpretation
NOT ESTABLISHED. Both L30 native scores fell below .4762 majority. Both S30 native scores exceeded .3813 majority. The DOFA S30 gain over native was matched by an equal-byte gate. Prithvi lost .0489 there. The partial criterion failed and the five-trunk GPU test remains open.

## C · Alternative hypothesis
Calendar-dependent gain or the shift in local growing seasons may explain the apparent DOFA benefit. Seven L30 towers offer limited support. Prithvi already consumes time and location.

## U · Limits
No GPU available, three trunks unmatched. No capacity or deployment speed inference. Source medians differ. Repeated seeds cannot establish geographic generalization.

## Retrospective facts
runs/archive.csv summarizes 967 rows from MA-1079 through MA-1094 into 501 points across 52 panels, 47 with multiple points. Source CSV hashes in runs/pins.json. Mean quality and maximum serialized cost across repetitions, retaining each MA-1093 row budget as a distinct option. MA-1087 calibration and MA-1088 reference separated. Lower MAE wins, otherwise higher quality wins. Of 63 mirror/view points, 13 are undominated on storage and quality. Among 47 timed mirror/view points, 15 are undominated including CPU time. Missing time leaves 182 of 501 three-axis flags blank. Timings are source-specific batch, partial or dataset measurements. These descriptive counts include diagnostic shifts and repeated budgets. They do not establish independent successes, overturn source gates or define a cross-task ranking.
