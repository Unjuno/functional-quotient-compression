# MA-1087 • FAIL on unseen missing-band combinations

## H — Hypothesis
Conditioning feature rotations on available wavelengths improves missing-band classification over conventional masks and recalibration-free controls at lower storage than a classifier bank.

## T — Facts
PA345 and PA347. Protocol d15b3ae0, freeze 9155c349. DOFA on 400 training and 300 spatial validation EuroSAT images, all ten classes. Minimum distance to current and MA-1079 training sites 5.24 km. Five known and five held masks. Seeds 87/187/287. No missing values entered the stem. Each column is mean macro F1 over seeds and masks. The right column comes from the descriptive follow-up fixed at 3212d56f after scoring. It uses the same training images with the evaluation mask catalog and no evaluation labels.

| Readout | Head bytes | Unseen masks | Known evaluation masks |
|---|---:|---:|---:|
| Joint | 37504 | .53632 | .77144 |
| Mask bias | 37880 | .54105 | .77459 |
| Gate | 49856 | .54695 | .77914 |
| Rank four | 51200 | .55176 | .77860 |
| View | 49856 | .54246 | .77941 |
| Private bank | 160552 | .46391 | .78074 |

Intact-only probe .43581, wrong address .53544. View won one mask against rank four. The difference ranged from +.01573 to −.03416. The five-band removal scored .33945 View vs .74575 calibrated private. Native payload 444713048 bytes. View saves 68.95% of private head bytes but only .025% of total. 1500 inputs × 17 tokens, 27.606 s native forward including kernel generation. Additional View head .00325 s vs gate .00318 s, roughly 54.33 images/s end to end excluding I/O. The timer for head calls also includes payload digest construction amortized over 20 repeats. Timing is descriptive.

## D — Interpretation
FAIL. View falls short of the .005 partial margin over mask bias and trails the equal-byte gate. The large calibrated gap mostly disappears when shared heads get the same mask exposure. Even the unconditioned joint head ends within .00931 of the calibrated bank. No demonstrated need for five private heads and no Mirror-specific advantage.

## C — Counter-hypothesis
The training mask matrix has rank four because adjacent bands always disappear together. Missing individual bands may require independent coverage. Exposure also changes which inputs the optimizer sees. This test cannot isolate either explanation.

## U — Unresolved
The follow-up reused scored images. It is descriptive only. No independent hardware, real sensor failure, exhaustive subset, near-convergence or general capacity claim. Spatial validation is resampled from a public benchmark, not a new dataset.
