# MA-577 and MA-579

Fact. Both tied-angle tests missed their quality gates. Exploratory replay (PYTHONPATH=source python tests/diagnostic.py) stores seed, family, calibrated test NMSE and optimistic minimum across the original candidates. Even the test-set minimum averaged 0.016012 for scalar angles vs 0.015670 for signs. This diagnostic cannot be used for selection. Calibration regret was particularly large for angles in 579013.

Interpretation. One common angle does not reliably provide enough diversity in these fixtures. MA-577 also weights precisions unevenly through raw errors. No general conclusion about all orthogonal gauges.

Redesign. For the next MoE screen separate task modulation from quantization-only changes, include identity as a calibration candidate, allow independent pair rotations and account for folded versus runtime transforms.
