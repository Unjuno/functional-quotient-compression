# MA-1080 · The paired alignment did not recover held spectrum quality

**D · FAIL.** Both native reference scores passed the support check. The paid rotation missed the 0.005 advantage over the strongest compressed comparison on both sensors. Reversing the sign helped on one and hurt on the other. [Decision](runs/DECISION.json) · [All comparisons](TABLES.md) · [Interactive Japanese viewer](EXPLORER.html)

## H · Hypothesis

An instrument sign and a wavelength-dependent angle, learned from paired endpoint bands, should improve seven-class segmentation in two held sensor–band combinations. The test requires beating stationary and ordinary sensor maps while preserving the quality of the native DOFA controls, reducing the paid bytes, and meeting CPU timing gates. [Protocol](PROTOCOL.json) · [Freeze](FREEZE.json)

## T · Facts

The official DOFA ViT-B/16 retains all 12 blocks. The reloaded model and official model agreed exactly on patch and pooled outputs for 224-pixel random inputs and both 128-pixel instrument batches. We applied the final normalization tokenwise and fitted area-weighted ridge decoders on the resulting 8 × 8 token grid. A token predicts one label over a 48 × 48 pixel cell. The main mIoU weights every valid pixel by its actual count. [Implementation and data attribution](README.md).

The ACG urban training archive provided 362 pairs, partitioned by scene into 213 training tiles, 39 for development and 110 for audit. There were 16, 4 and 9 scene groups respectively. All seven classes contributed to 14,503,217 valid audit pixels at the same locations on both sensors. Landsat used 480, 560, 870 nm for fitting and 480, 650, 870 for the held list. Sentinel-2 used 490, 665, 842 and then 490, 560, 842. The listed middle pages were absent from the corresponding instrument's training and development. Green normalization came only from Landsat and red normalization only from Sentinel. Other than the static comparator's precomputed catalog, no fitted object used the held spectral lists. Nominal wavelengths, bandwidths and dispatch are paid.

A rank-8 bank replaces the full DOFA final weight matrix while retaining each output channel's spatial mean. On 13,632 training patch pairs, we fitted the two anchor rotations in closed form, then interpolated at each sensor's physical center. Relative to the same bank, gate, shift and unrestricted two-channel controls were calibrated using the same training sites. The native grid chose ridge 0.001 on development seeds 108011–12. Each final seed 108021–23 used 181 paired training sites, respectively 20,962, 21,242 and 20,984 valid tokens across both instruments. Only the independent pair splits the common training pool by sensor. No gradient updates. The static comparator and reverse-sign intervention reuse the native and rotation heads respectively.

| Method | Total bytes | Known L / S mIoU | Held L / S mIoU | Generator ms L / S | Batch 4 ms L / S |
|---|---:|---:|---:|---:|---:|
| Native shared | 444,882,332 | .20196 / .19092 | .17128 / .17157 | 16.99 / 23.35 | 554 / 546 |
| Native independent heads | 444,903,984 | .20264 / .19633 | .13493 / .13866 | 15.76 / 20.80 | 555 / 573 |
| Native + sensor offset | 444,885,484 | .20169 / .19342 | .16394 / .17869 | 16.38 / 21.47 | 547 / 551 |
| Rank 8 + spatial mean | 350,124,716 | .20196 / .19092 | .17087 / .17180 | 8.58 / 10.15 | 536 / 580 |
| Rank 8 + sensor offset | 350,127,860 | .20169 / .19342 | .16325 / .17863 | 9.05 / 11.03 | 524 / 519 |
| Diagonal gate | 350,130,932 | .19490 / .19236 | .16524 / .16481 | 9.68 / 11.24 | 551 / 462 |
| Constant angle | 350,126,324 | .19886 / .18879 | .16481 / .16462 | 13.23 / 15.88 | 549 / 577 |
| **Wavelength rotation** | **350,127,852** | .19938 / .18861 | **.16552 / .17356** | 13.79 / 14.21 | 538 / 529 |
| Opposite sign, same head | 350,127,852 | .19860 / .18904 | .17806 / .15990 | 13.75 / 14.78 | 540 / 561 |
| Free two-channel maps | 350,149,452 | .19420 / .19175 | .17147 / .18090 | 12.56 / 15.74 | 558 / 535 |
| Exact two-list catalog | 345,188,572 | outside catalog | .17128 / .17157 | .011 / .012 | 526 / 492 |

Mean over three subsamples. Times are medians for held spectra only. The free map had the highest mean mIoU of the five designated simple compressed controls. Rotation minus free was −.00595 [−.01657, +.00356] and −.00735 [−.01319, +.00003]. The 95% intervals, from 2,000 paired scene draws, include zero. The strict-gate failure does not establish statistical inferiority to the free map. The opposite-sign comparison gave −.01254 [−.02262, −.00161] on L and +.01366 [+.00610, +.02701] on S. With the rotation head fixed, removing rotation entirely yielded .17078 / .17010. The sign test fails on L.

The full native generator occupies 104,419,000 B. The rank-8 generator occupies 9,661,384 B. Rotation adds 3,136 B, giving a 21.30% total reduction against native with the same-size readout. The gate is 3,080 B larger than the rotation. A free map costs 21,600 B more than the rotation. The common trunk with paid metadata costs 340,441,576 B and a single head 21,756 B. The independent pair costs 43,408 B. Every dynamic call emits a kernel plus bias of 2,362,368 B. The [raw timing traces](runs/CLOCK.json) contain 660 measured windows. Matrix MAC estimates for native, rotation and rank 8 are 158.01, 88.71 and 87.53 million per list. Batch totals are 22.705, 22.636 and 22.634 billion. CPU timing gates fail for S, where rotation is 14.4% slower than the gate in the batch measurement. Sampling variation is visible in repeat timings even for identical work. Feature preparation took 404.8 and 83.5 seconds on train and development, head preparation 32.3 seconds, and feature extraction 220.7 and 235.3 seconds on known and held spectra. Additional fit, compilation and per-method costs are in the [preparation manifest](runs/DEVELOPMENT.json).

### Descriptive checks, outside the primary decision

* [Catalog crossover](reporting/CATALOG.json). Exact FP32 storage costs 9,450,304 B for four fixed three-band entries and 11,812,840 B for five. The two measured final entries reproduce native exactly. Four or fewer cost less than the dynamic rank-8 alternatives, while five through eight cost more. Only storage is tested for the extra entries. This can change with precision or a different encoding.
* [Matched features](PAIRED.csv). The held-list cosine between full patch activations rises from .3820 for rank 8 to .4177 with rotation, and to .5091 with free maps. Comparing the same sites with a one-tile roll inside each scene gives final token cosine excesses of .0160, .0184 and .0198 respectively. Pixel-weighted prediction agreement is .5259, .5414 and .6443. Agreement with the other sensor does not measure correctness. This diagnostic was specified [during the run](reporting/DIAGNOSTIC.json) before looking at the held scores.
* [Readout exchange](CROSS.csv). This [post-outcome check](reporting/CROSS.json) uses exactly the same images and no additional fits. Dispatching the independent native heads by middle-band role instead of sensor gave .14310 / .14786. The gains relative to sensor dispatch were .00817 [−.01196, +.02682] and .00920 [−.00900, +.02523]. Swapping them on familiar inputs hurt both, to .11862 / .12709. An equal-logit ensemble yielded .15329 / .16027 on held spectra. The pooled single head beat private dispatch by .03635 [+.01608, +.05775] and .03291 [+.01177, +.05971]. Constant S sign picks the better observed direction on the two held combinations. It is a retrospective explanation, with no independent confirmation here.

## Interpretation

With two fixed configurations the compiled catalog is both exact and smaller than every learned dynamic option. Across open lists most of the savings come from retaining the low-rank spatial-mean bank. The rotation does improve one alignment statistic. It does not satisfy the required gain in both segmentation results. Pairing sensors at the same location looks more useful to the common classifier than to the proposed rotation.

## C · Counter-hypothesis

Each private head has half the number of training images of the shared head, and instrument family is confounded with the middle spectral role during fitting. Changes in response scale, label granularity, spatial resampling and domain differences may account for the measured gap. The unrestricted map changes scale as well as direction and spends extra bytes. No experiment here identifies an intrinsic advantage of unconstrained maps.

## U · Limits

These are two familiar equipment families, nominal spectra, one scene-group split, and coarse predictions on one labeled corpus. Paired urban imagery can differ in acquisition date, orientation and effective resolution. The archive withholds exact coordinates. Scene IDs do not establish geographic or temporal independence. The three seeds are correlated fits, and no independent logical-function count, original benchmark score or GPU claim follows.

### Relation to MA-1079

MA-1079 failed when approximating a teacher's second spatial bank, with a localized 705 nm reconstruction error and an effective mean-preserving repair. Here the mean is already preserved. The proposed rotation instead optimizes paired sensor response alignment, improves that alignment and still misses the task gates with a sign reversal by sensor. The shared output constraint is worth monitoring. These two observations do not establish one structural cause. Do not promote either orientation or retry an unchanged rotation on the strength of these results.

## Verification

[Verification](VERIFICATION.json) covers 37 byte-exact rebuilt inference files, 70 hashed feature caches with the original first and last minibatches re-encoded (1,110 image calls, maximum absolute difference zero), independent reconstruction of the two confusion matrices per scored row, 126 quality rows, 84 paired interval comparisons, four envelope intervals and 660 timing observations. All 16 tests passed. The initial verifier tried to subscript a filesystem path. A [wrapper](verification/check.py) provides the path join and reruns every check with no change to the frozen verifier file or analysis. [Descriptive cross-check](reporting/CROSS_CHECK.json) reproduces 16 primary means exactly. The [feature diagnostic record](reporting/DIAGNOSTIC_CHECK.json) is separate from the preregistered verification.
