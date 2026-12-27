# MA-1081 · PASTIS-HD · NOT ESTABLISHED

## H · Hypothesis

A small sensor-conditioned contrast gain whose strength depends on nominal sampling ratio should improve geographic transfer at held ratios by at least .005 mIoU over every simple control, stay within .010 of the best strong control, and lose at least .002 under each coordinate intervention. It should preserve known-condition performance and save serialized head and total bytes against per-cell classifiers. See the [registered rules](PROTOCOL.json).

## T · Facts

The official AnySat release was reduced to the required projectors and shared encoder. Its self-supervised training included PASTIS-HD. Novelty concerns supervised readout training. The geographic split has 72 training, 20 development and 64 test sites. S1 and S2 at sampling ratios 1 and 3 supplied training inputs. SPOT and ratios 2 and 4 were withheld. Spatial coarsening of the same images simulates altered sampling, with no new acquisition at those scales. Three fitted seeds 1081021–1081023 used the native development choice of 24 epochs and 288 updates. The 468 rows cover 13 policies, three seeds and 12 sensor × scale cells. Four policies reuse trained heads under changed coordinates or interpolation.

| Held geography | Native | View | Gate | Spatial | Private | Interpolate | Fixed strength |
|---|---:|---:|---:|---:|---:|---:|---:|
| Known S1/S2 | .22380 | .22643 | .22650 | .23325 | .23327 | .23327 | .23480 |
| New ratio S1/S2 | .19069 | .19610 | .19647 | .20093 | .19878 | .20590 | .19854 |
| SPOT known ratios | .14426 | .14522 | .14347 | .14468 | .13916 | .13916 | .14486 |
| SPOT new ratios | .14501 | .14648 | .14160 | .14683 | .13916 | .13154 | .14757 |

Scores average mIoU over seed and sensor-ratio cells using 34,391 valid ground positions. With 2,000 paired site resamples conditional on two tiles, View minus spatial was −.004831 [−.009775, +.000005] on held S1/S2 scales and −.000351 [−.003120, +.002631] on held SPOT scales. These descriptive intervals do not measure geographic uncertainty beyond these tiles.

## D · Registered decision and interpretation

**NOT ESTABLISHED.** Native known and held-ratio mIoU missed .28 and .22 respectively. The two SPOT panels also fell below .15. All four panels are ineligible. The view meets the byte and CPU bounds. Even ignoring eligibility, both scale panels miss the simple-control margin and coordinate-use requirements. No conclusion of superiority, capacity growth or necessary private parameters follows.

The measured encoder is 403,812,752 B. View uses 43,532 B for the head against 123,424 B private, 43,452 B gate, 43,540 B spatial and 31,100 B native. The reduction versus private is 64.73% of head bytes and only 0.0198% of deployed bytes. Total View deployment is 403,856,284 B. Active principal MACs per image at ratio 4 are 34.686G, 34.687G and 29.408G for S1, S2 and SPOT with 10,618,368 local operations counted separately. CPU median times per four images were 2045, 2083 and 1520 ms, or 1.116×, 1.029× and 1.011× native. Each sensor had five of nine View rounds faster than native. Dispersion precludes a speed claim. See [timing sensitivity](LATENCY.csv) and its [scope](reporting/README.md).

## C · Counter-hypothesis

A local filter could explain the small gains over a pointwise classifier. Fixed strength and a separately trained scale-free spatial control both beat the View on each held-ratio panel. The nominal scale coordinate may amplify local variation without matching the actual information lost to coarse sampling.

## U · Unresolved

In a post-outcome breakdown of the original rows, native known mIoU is .1603 and .2722 on the two tiles. Corn support is 97 versus 2,762 pixels. Native other-crop IoU falls from .2041 on known cells to .0006 on SPOT at new ratios. Geography, label mix, radiometry and the change from four dates to a single image remain confounded. More independent regions, native multi-resolution acquisitions, a stronger supervised baseline and longer training would require a separate protocol. The [event-disjoint flood follow-up](flood/README.md) has its own eligibility and decision.

## Provenance

The freeze is e3d807670ff0a97781a7071c50a1cc79f4c2173e. After an executor interruption the audit resumed with the same opening record and all twelve extracted feature files. It verified 256 test objects before timing. No previously completed timing window existed at resume. The original and reduced encoder comparisons and per-policy hashes are retained. The flood fit was interrupted before opening its test data and restarted with the same development rules. Training wall times reflect shared CPU use.

## Predeclared decomposition · Facts

On held S1/S2 ratios the frozen View scored .190294 without contrast, .190303 with patch-only contrast, .196158 with subpatch-only contrast and .196103 with both. For the spatial control the values were .187297, .187289, .200882 and .200934. These are interventions on the same weights. Both halves remain in the pointwise path. The improvement is localized to the subpatch contribution on this panel. Patch-only contrast changed no interior decisions. Folding the gain into the contrast coefficients changed no argmax across 2,654,208 vectors, with maximum absolute logit difference 6.68e−6. This is consistent with ordinary constrained local filtering. See [decomposition](DECOMPOSITION.csv) and [equivalence checks](ALGEBRA.csv).
