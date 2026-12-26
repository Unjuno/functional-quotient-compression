# MA-1080 AM-01 · Green on Sentinel-2 benefited from mixed training, red on Landsat fell short

**D · FAIL** for the registered shared-readout hypothesis. Both native floors were met. The sign-specific and common-sign rotation tests also **FAIL**. [Decision](runs/DECISION.json) · [Complete tables](TABLES.md) · [Interactive Japanese comparison](EXPLORER.html) · [Verification](VERIFICATION.json). The original [urban decision](../RESULTS.md) stands separately.

## H · Hypothesis

The [urban observation](../RESULTS.md) suggests that exposing one readout to both spectra helps it handle a new assignment of the middle band. If this gain comes only from twice as many images per classifier, dividing the pool into complementary assignments should remove it. The [registered test](PROTOCOL.json) requires positive gains in both half fits and at least .005 on both sensors for the five main contrasts, as well as benefits in bytes, paired intervals and batch timing. A separate test asks whether a common orientation can rescue the sensor-specific rotation without extra data.

## T · Facts

We kept the parent's DOFA ViT-B/16, normalization, nominal wavelengths, low-rank bank, sensor maps and angles fixed. The 128 × 128 footprint uses an 8 × 8 token grid. Each token predicts one class for a 48 × 48 region of the 10 m label raster. L and S denote the Landsat 8/9 OLI family and Sentinel-2 MSI. The known middle bands are green on L and red on S. The crossed lists exchange those roles and retain the outer bands. The seven class names in the paid trunk metadata and the readouts are new for Chesapeake. [Methods, sources, licenses and reproduction](README.md).

Ten training scene groups provided 311 pairs. Two groups (126 pairs) remained unused. The eight fresh evaluation groups contain 193 pairs with 28,385,063 valid pixels across seven classes in each panel. The scene and tile identifiers differ from urban. Actual geolocation is unavailable. Within the new task all methods use the same locations and masks in the two panels.

The five training subsamples 108111–108115 each drew 264 sites. The shared head used 528 images. Each private head used 264, one instrument at every site. Each of the two complementary fits used one image per site, 132 L and 132 S, with the instrument reversed between fits. The reported limited score averages two separately deployed models' mIoUs. There is no prediction averaging in that score. The separate mean control averages two logit arrays. Ridge .001, coverage weighting, a double precision solve and FP32 deployment were fixed before scoring. There were zero gradient updates.

The [freeze](FREEZE.json) was committed at `7e5e73b9` before opening the evaluation scenes. The table contains 310 scores over 16 methods. The compiled policy applies only to the crossed lists. Intervals are 95% paired percentiles from 4,000 draws of eight scene groups. Each draw uses the same scenes for both members of the contrast and retains all five subsamples.

### Quality and cost

| Policy | Known L / S | Crossed L / S | Total bytes | Generate L / S ms | 4 images L / S ms |
|---|---:|---:|---:|---:|---:|
| Shared native | .27727 / .27528 | .16432 / .26526 | 444,882,452 | 18.89 / 19.44 | 605 / 534 |
| Half A | .27685 / .27451 | .16430 / .26356 | 444,882,452 | 20.05 / 20.34 | 493 / 605 |
| Half B | .27521 / .27476 | .16453 / .26372 | 444,882,452 | 17.95 / 20.42 | 440 / 538 |
| Private by sensor | .27977 / .28290 | .16057 / .18069 | 444,904,088 | 20.39 / 19.09 | 624 / 532 |
| Private by middle band | .27977 / .28290 | .16662 / .25751 | 444,904,088 | 20.34 / 21.14 | 578 / 539 |
| Mean private logits | .19040 / .23222 | .16521 / .21509 | 444,904,112 | 19.40 / 20.06 | 438 / 566 |
| Native + offset | .27579 / .27545 | .16374 / .25171 | 444,885,612 | 22.37 / 22.44 | 574 / 575 |
| Exact two-list catalog | outside catalog | .16432 / .26526 | 345,188,700 | .02 / .02 | 416 / 519 |
| Rank 8 + spatial mean | .27726 / .27527 | .16427 / .26536 | 350,124,836 | 7.49 / 10.07 | 561 / 545 |
| Diagonal gate | .27378 / .27550 | .16208 / .22759 | 350,131,052 | 10.45 / 12.24 | 582 / 492 |
| Free paired maps | .27617 / .26802 | .16648 / .27278 | 350,149,572 | 12.34 / 17.18 | 580 / 550 |
| Sensor rotation | .27557 / .27619 | .16729 / .27313 | 350,127,972 | 14.79 / 16.00 | 547 / 554 |
| S orientation, refitted | .27563 / .27544 | .16593 / .26880 | 350,127,980 | 12.50 / 14.46 | 584 / 500 |

Scores are mean seven-class pixel mIoU. Timings are medians on the crossed inputs. The generator is included in the batch. The [traces](runs/TIMING.json) cover three CPU threads and nine measured batches per method and instrument. The independent generator and classifier regions used 15 and 31 calls respectively after three warmups. Batch medians span 440–605 ms on L for identical native shared and single-exposure work. Treat measured speed ranks cautiously.

The trunk is 340,441,584 B. Replacing two native readouts with one reduces their serialized cost from 43,504 to 21,868 B. This saves 49.73% of the head and .00486% of the deployment. Routing the two private heads by middle band has the same size as sensor dispatch. Averaging both logits spends another 24 B and doubles the readout MACs. Rank 8 saves 94,757,616 B against native. Adding the sensor rotation costs 3,136 B and adds 1,179,648 matrix MACs per list. The free map costs 21,600 B more than the rotation at the same MAC proxy. Native, rank 8 and rotation use 22.705, 22.634 and 22.636 billion batch MACs respectively. The exact two-list catalog has the smallest payload of the tested methods and reproduces native. It has no other list support.

Each full fit has 33,792 valid training tokens, each single exposure 16,896. Training feature extraction took 598.16 s and fitting took 72.80 s. The known and crossed extractions took 357.80 and 380.41 s. Both classifiers in a private pair see the same labels on the same sites. Reusing heads for the fixed interventions does not exempt them from storage.

### D · Why the criteria failed

| Delta on crossed spectra | L with 95% interval | S with 95% interval |
|---|---:|---:|
| Shared − private | +.00375 [+.00060, +.00837] | +.08458 [+.06336, +.10357] |
| Limited − private | +.00385 [+.00084, +.00822] | +.08296 [+.06177, +.10096] |
| Shared − by role | −.00230 [−.00365, +.00354] | +.00775 [−.00246, +.01987] |
| Limited − by role | −.00220 [−.00384, +.00412] | +.00613 [−.00423, +.01681] |
| Shared − mean | −.00089 [−.00218, +.00462] | +.05017 [+.02138, +.07086] |
| Rotation − free | +.00081 [−.00752, +.00301] | +.00035 [−.00628, +.00903] |
| Common sign − rotation | −.00136 [−.00196, +.00282] | −.00433 [−.01047, −.00126] |

On L all five main sharing gains fall short of .005. On S the point criteria pass, but both by-role intervals cross zero. Both single exposures improve on private dispatch on both sensors. The limited mean gives .16442 / .26364, close to full shared at half the exposure per classifier. On familiar spectra the private classifier is better, with the largest native sharing loss .00839, below the .01 trade-off flag.

The original rotation has slightly higher crossed means than the strongest simple compressed control, free, on both lists in this task. This reverses the primary urban ranking. Neither advantage reaches .005. The S batch is also 12.6% slower than the diagonal gate. Forcing the common S sign with a refitted head lowered both means. Inverting the signs at inference with the rotation head fixed produced .16547 / .26920. Removing the rotation under that head gave .16535 / .27302. In particular the S rotation result differs from this last intervention by only .00011. The paired 95% interval for removal minus rotation is [−.00484, +.00147].

### Unequal group sizes and per-class results

Two of eight evaluation groups supply 114 of the 193 tiles. [Leaving out individual groups](SENSITIVITY.csv) gives shared minus private ranges +.00196 to +.00533 on L and +.08097 to +.09339 on S. Weighting the eight group mIoUs equally gives +.00202 and +.06961. The equal-group comparison of rotation with free changes to −.00219 / +.00013. Its leave-one-out sign varies for both sensors. No scene was dropped from the registered test.

[Class IoUs](CLASSES.csv) localize the shared advantage on S. Tree canopy rises from .0655 in the private model to .5643 in the shared one, accounting for about 84% of the mIoU gain. The by-role control recovers .5132. On L the shared tree IoU falls from .65234 to zero on exchanging green for red. Low vegetation and water account for most of the remaining mIoU on that list. The all-canopy training-majority prediction yields .07592 mIoU. Classes with positive ground-truth support but nearly zero recovery remain in the score.

### Post-outcome diagnosis of the Landsat collapse

[Question](reporting/FACTORS.json) · [Rows](FACTORS.csv) · [Path decomposition](PATHS.csv) · [Checks and radiometry](reporting/FACTORS_CHECK.json). After reading the class scores, we varied three inputs to the frozen native shared model. The two compliant endpoints stay fixed. The six crossed diagnostics per instrument deliberately supply one or more inconsistent inputs. They describe sensitivity on the opened scenes and are excluded from the deployment frontier.

| Changed from the training configuration | L mIoU | L tree IoU | S mIoU | S tree IoU |
|---|---:|---:|---:|---:|
| None | .27727 | .65234 | .27528 | .65399 |
| Image page only | .25834 | .64122 | .26584 | .56182 |
| Normalization only | .27445 | .61365 | .25281 | .63688 |
| Wavelength list only | .16178 | .00005 | .27143 | .59732 |
| Page and normalization | .27376 | .65067 | .27075 | .62479 |
| Page and wavelengths | .16334 | .00018 | .22580 | .32677 |
| Normalization and wavelengths | .16324 | .00000 | .26444 | .64114 |
| All three | .16432 | .00000 | .26526 | .56431 |

On L, the correct new spectrum is 480, 650 and 870 nm. Telling the official generator that list while it still sees the familiar normalized green image maps 99.15% of canopy pixels to low vegetation. The original green list gives 14.09%. With all three switches the error rate is 99.30%. Changing the wavelengths on L lowered tree IoU by .614 to .652 across switch orders. Averaging all six orders gives a −.64343 contribution from the wavelength list, +.00249 from the image and −.01139 from normalization. Their sum is the −.65234 change. For total mIoU, the three contributions are −.10934, −.00580 and +.00220. These differences measure the joint response of the generated filter, the fixed backbone and the fitted head.

The S behavior depends more strongly on order. The change in tree IoU associated with the wavelength list ranges from −.23505 to +.00427 across orders. Page and wavelength changes together without updated normalization give .32677. Restoring the corresponding normalization gives .56431. A single sensor-independent explanation is inadequate.

[Official model replay](reporting/OFFICIAL.json) used the first tile in each of the eight groups for both sensors and both endpoint lists. The maximum discrepancies were zero at the patch, pooled and readout-feature outputs. On these eight normalized crossed images per sensor, the projection of the change in the middle-band convolution onto the total patch change is 97.94% for L and 98.92% for S. This is a signed linear decomposition of the patch difference. The root mean square patch change was actually larger on S (.648 versus .544) despite its smaller task loss. The magnitude of the feature change alone does not order these two task losses.

## Interpretation

Training on mixed spectra helps relative to sensor-only dispatch even at equal image counts per classifier. Most of the apparent benefit on Sentinel-2 can be reproduced with two unmodified private heads routed by middle-band role. The large Landsat loss is already present in the official wavelength path and the native shared decoder. The readout's behavior under a shifted feature distribution is a plausible bottleneck. Rank 8 plus spatial means closely tracks native even when native fails. A small approximation error alone therefore cannot guarantee task utility.

The rotation is a point-estimate frontier option on Chesapeake. Sampling another task, requiring an improvement of .005 or switching the sign policy changes the interpretation. Neither the rotation nor the by-role control establishes independent logical functions, a storage frontier at convergence, or transfer to a new instrument family.

## C · Strongest counter-hypothesis

Expertise tied to the spectral role, coupled with poor transfer of the pooled decoder to the Landsat red feature distribution, can explain the gains over sensor dispatch. Coarse labels, unequal training histograms and the inherited urban normalization interact with this shift. A readout learned specifically for every combination could alter this comparison. Such a readout would require data from the held pairs.

## U · Limits

One acquisition-group split, anonymous coordinates, repeated fits on correlated samples, eight evaluation groups and coarse spatial support. The off-diagonal diagnostics intentionally mismatch physical metadata. They cannot establish real-sensor performance under those combinations or validate modifying any physical wavelength. No additional selection, changes to the parent decision or GPU inference.

## Verification facts

The [verifier](VERIFICATION.json) reproduced 310 rows, 172 intervals and all confusion tables with zero reported metric or interval difference. It checked 1,760 timed windows. All 81 newly generated files matched byte for byte and the seven reused generator files matched their original digests. Across 41 feature files the 663 examples rerun at each file's ends had maximum error zero. All ten tests passed. Elapsed times are the original traces. The class and switch analyses have separate digests and do not enter the registered verdict.
