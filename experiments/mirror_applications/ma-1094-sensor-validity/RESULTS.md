# MA-1094 • FAIL on cross-sensor validity

## H — Hypothesis
A compressed TerraMind target View retains bidirectional native quality, beats simple source-only predictors and supports reliable rejection when inputs are occluded.

## T — Facts
PA346, PA349 and PA241. Protocol c8f40265 and freeze 112eebd3. Calibrated on 16 prior sites, evaluated on 32 new paired sites from shards 2,12,22,32,42,52,62,72. Two draws per site and condition, seeds 109400 and 209400 plus shard. A 32×32 center was replaced by source means within 64×64 crops. Lower standardized MAE is better.

| Target and source condition | Native | Shared96 | View | Affine | View accepted | Accepted MAE | Fallback MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Radar, clean | .5485 | .5493 | .5490 | .6528 | 16/32 | .5188 | .6112 |
| Radar, occluded | .8183 | .7969 | .7916 | .6768 | 2/32 | .6628 | .6685 |
| Optical, clean | 1.1906 | 1.0781 | 1.0650 | .8582 | 25/32 | .9865 | .9562 |
| Optical, occluded | 1.1086 | 1.0116 | 1.0458 | .8709 | 27/32 | 1.0202 | 1.0219 |

Both native directions beat clean cyclic mismatch (.9953 radar and 1.2649 optical). Clean View detail errors were .4608 and .4202 vs zero-detail .4300 and .1661. Center error rose from .5450 to 1.2398 radar and 1.0896 to 1.1714 optical. View payload 2350305284 bytes vs native 2362015612 including 776 bytes each for policy and fallback. Two draws use 32 generated tokens and eight diffusion steps total per site. View processed 1.04–1.14 estimates/s on CPU.

## D — Interpretation
FAIL. The optical estimate lost to both mean and affine predictors. Masked radar output acceptance missed the 25% floor. When radar input was masked, optical acceptance increased even as center quality deteriorated. Lower error among accepted images cannot by itself establish useful calibration.

## C — Counter-hypothesis
Broad appearance can track scene identity while local structure is absent or invented. A centered constant outperformed View on average in both directions. Two stochastic generations can agree despite lost source information. A mask can also alter overall output scale, reducing global error while increasing local error.

## U — Unresolved
Small paired sample, acquisition differences, simulated occlusion and four-step diffusion. Neither generated nor fallback outputs constitute observations. No proof that complementary sensor information can be recovered. Actual cloud and radar shadow domains require new checks.

## Verification
The first fallback equality check used a relative tolerance of 1e-7. Comparing per-site reductions before and after pixel selection gave a maximum absolute difference of 2.3842e-7 across all 384 results. The FP32 replay check uses relative 1e-6 and absolute 1e-7. Acceptance bits match exactly. No scoring or policy change.
