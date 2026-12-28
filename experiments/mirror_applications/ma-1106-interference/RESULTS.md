# MA-1106 | NOT ESTABLISHED

## H · Hypothesis
Zeroing conflicting signed directions improves pair NLL by .01 against calibration, TIES and direct mixing at lower storage.

## T · Facts
Seeds 110601–110603, 25 unseen even-positive contrasts per seed. Full protocol and orientation in FREEZE.md. Maximum projector drift under invertible refactorization 1.26e-14. Flips relative to logit subtraction.

|Method|Pair NLL|Balanced accuracy|Individual NLL|Flips %|Bytes|
|---|---:|---:|---:|---:|---:|
|Direct|2.4694|.2608|.3571|70.57|87944|
|Logit difference|.1046|.9591|.3571|0|87944|
|Shared|3.8244|.1657|.4445|80.98|78728|
|Calibrated|7.7488|.0554|1.4854|91.32|78728|
|TIES|7.6051|.1290|1.4854|84.64|78728|
|View|12.1129|.0327|1.4854|93.93|78728|

Warm CPU times averaged 17.45 ms for View and 13.46 ms for direct. See README.md for timing boundaries.

## D · Interpretation
NOT ESTABLISHED. Direct accuracy misses .60. View saves 9216 bytes but has the worst pair loss. This design cannot identify an intrinsic cost of directional interference.

## C · Counter-hypothesis and post-hoc facts
The base predicts odd while all contrasts label even positive. Three byte-identical native payload replays gave mean balanced accuracy .0204 for the base alone, .9671 when reversing both update and label orientation, and .9815 when subtracting the base logit from direct predictions. Every pair is solvable by inverted parity alone. High scores on these diagnostics do not demonstrate compositional skill.

## U · Limits
Post-hoc comparisons reuse the evaluation images. Future tests need a base task orthogonal to the contrasts and both orientations, including same-parity pairs. The two-direction amendment preceded development. Calibration is inspired by PA357.
