# Post-hoc drift replay and redesign
From MA-205 run python diagnostic/checkdrift.py. It replays both primary methods and asserts exact inference payload hashes. Columns give method, steps, increases above 1e-8, mean linear term, mean quadratic term, mean actual loss change, max decomposition error. For fixed orthogonal output views and backbone displacement S, mean old loss change equals gradient dot S plus mean square of X S. Orthogonality leaves the positive second term.

Exploratory amendment A1, separate seeds 205111 through 205113, aligned only. Use identical training and compare conflict, orthogonal, extra replay and bounded conflict. For bounded conflict scale the corrected displacement by clamp(-linear / quadratic, 0, 1) per step. Test whether final NMSE improves on conflict with less forgetting. No changes to primary decision. Measure number of fully blocked steps and charge one additional old batch projection per old task per step.

Run python diagnostic/bound.py then python diagnostic/lock.py. Means columns are final NMSE, forgetting, training seconds, model and replay bytes. The lock comparison was added post-hoc.

H A finite-step constraint reduces both forgetting and error relative to conflict projection.
T Three separate aligned seeds. Bounded mean NMSE 0.000175 vs conflict 0.090295, extra replay 0.002044 and lock 0.000330. Mean signed forgetting -0.000004 vs conflict 0.12027. Fully blocked 148 of 720 steps. All use 4480 inference bytes. Bounded requires 49152 replay bytes and 31457280 extra forward MACs relative to conflict.
D PROMISING exploratory only. Primary MA-205 remains FAIL.
C Near freezing is effective by construction. Lock needs no replay and takes less than half the time.
U Independent teachers, nonlinear maps, and equal-time comparison. The bound concerns aggregate retained-example loss in exact arithmetic.
