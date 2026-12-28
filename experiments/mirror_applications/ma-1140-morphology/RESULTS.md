# MA-1140

H (hypothesis) Two coordinates per joint compress calibration while preserving rollout and energy accuracy on held shapes and dynamics.

T (facts) Seeds 114001–114003. Per seed 24 source bodies and two held graph shapes with disjoint mass and actuator ranges. 256 trajectories of 100 steps per method per seed. Reference simulation initially aborted on a batch dimension error before scoring. Fixed and retested per FREEZE.md.

|Model|B|State MSE|Relative energy error|
|---|---:|---:|---:|
|Mean|162|.545212|.24434|
|Rank one|246|.001987|.00759|
|Rank two|330|.00001670|.00671|
|Rank three|414|.00002854|.00637|
|Embedding|330|.00032322|.00760|
|Full|462|.00006158|.00539|
|Physical basis|330|.00000547|.00038|

D (interpretation) NOT ESTABLISHED. Numerical screen cleared. Rank two reduces state MSE in all seeds and saves 28.6 percent. Energy error rises against full. Mean batched CPU step .56 vs .47 microseconds. Physical basis is better on both quality axes for equal bytes.

C (alternative) The simulator coefficient vector is exactly a linear combination of reciprocal mass and actuator gain divided by mass. Projecting onto that span removes calibration noise. The result supports a physical prior without establishing any Mirror-specific effect.

U No native morphology network, nonlinear contacts or zero-shot transfer. Calibration required on both targets.
