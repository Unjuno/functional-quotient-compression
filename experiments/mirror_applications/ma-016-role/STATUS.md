# MA-016
H Role composition improves unseen role pairs under the aligned generator at low storage.
T Seeds 16011–13. 600 steps per arm. Aligned held MSE Mirror .001265 vs tie .003139, gate .003192, rank .002354, unconstrained additive linear .001701, unfactored angle .003295. Mirror/linear ratios .601, .745, .957. Seen .001249 vs unfactored .001258. Mirror 18508 bytes equals unfactored, vs linear 18572 and independent 149328. Mean aligned train wall 2.78 s vs tie 2.72. Private seen .03038 vs full .003025. See source/contrast.py for paired checks.
D PROMISING under the mean gate. One seed improves by only 4.3%. Fixed-budget transfer signal. No general capacity conclusion.
C The teacher exactly composes angles. The matched-size unfactored angle fits seen cells but has no learned unseen angle. Linear maps add deviations and omit nonlinear cross terms. Extra storage and routing cannot explain the equal-byte angle contrast, but inductive bias and optimization can.
U Real learned routing, convergence, multiplicative linear composition and unrelated role tasks.
