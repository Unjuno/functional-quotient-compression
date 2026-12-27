# MA-1088 • FAIL on whole-instrument transfer

## H — Hypothesis
Metadata-only orthogonal alignment of DOFA patch kernels improves target pixel mIoU by at least .005 beyond each deployable control in both source-only fits with a smaller adapter than full ridge.

## T — Facts
PA345, PA347. Protocol e89c32c7 and freeze 10116b3a. 241 tiles from 18 scenes for training, 121 tiles from 11 held scenes for evaluation. Seeds 88, 188, 288 select 85% of source tiles for one closed-form ridge solve per seed. Sensor statistics use only the source training pool. Every target sees the same four band roles. No target pixels for fitting. Each direction is an independent deployment.

| Method | Landsat → Sentinel | Sentinel → Landsat | Bytes |
|---|---:|---:|---:|
| Native | .14909 | .15420 | 444881700 |
| Source wavelengths | .18870 | .21494 | 444881700 |
| Block ridge | .16863 | .16098 | 444930932 |
| Full ridge | .18845 | .20594 | 447241084 |
| View | .15110 | .15496 | 444930932 |
| Reversed View | .14775 | .15285 | 444930932 |

Source-instrument references scored .22528 and .22338. View lost to substitution after every single-scene deletion. Each image uses 65 tokens and 12 blocks. View batch throughput was 23.11 and 16.74 images/s vs native 16.18 and 13.52. Fixed method order, one timed pass and identical dense graph after kernel preparation preclude a speed claim.

## D — Interpretation
FAIL. Neither direction met the .003 partial improvement over native. The same-byte unconstrained block control outscored View on both instruments. The best simple substitution incurred no extra storage over native. A full map reduced filter error substantially but did not beat substitution.

## U — Unresolved
Only two sensor families and four matched roles, pretraining exposure possible. Scene IDs are separated but instrument, acquisition date and sampling resolution can differ together. The archive has prior experimental use. This is a downstream hardware holdout. No claim about previously unseen hardware at foundation model training, semantic equivalence of wavelengths, or independent capacity.

## C — Counter-hypothesis and descriptive attribution

Preserving the classifier's source filter coordinates might matter more than matching target nominal wavelengths. In the post-result replay specified at 0c7ef52f all 528 original seed-by-method-by-direction-by-scene confusion matrices reproduced exactly. Changing just the filter weights to the source yielded .18850 and .21502. Changing just bias yielded .14924 and .15462. Thus the gains in this intervention track the filter weights. The mechanism behind the shift remains open. Reusing scored images provides no new confirmation sample.
