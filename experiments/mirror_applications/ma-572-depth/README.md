# MA-572

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh from a scratch copy with CPU PyTorch and NumPy.

Fit all 128 task-symbol transitions, with a learned input lookup held constant through the recurrence. Initial-only models use either four projected coordinates or a full vector. Persistent adds the projected address to the drive on every iteration. Independent duplicates all weights. None has no task cue. MLP applies tanh once to the addressed drive and ignores the noisy initial state. Its convergence fields represent a trivial one-pass output, not evidence of attraction.

Training uses final CE at step 12 plus 0.1 times mean squared state change. Audit stops when every example meets tolerance or at 100. Count success per case from the final update, including failures in the denominator. Report raw final accuracy separately. Clean versus perturbed state proximity measures local retention, not global stability. Identical seeds in both conditions reproduce training. One noise draw per input and level. Timing includes synchronized stopping checks for 128 cases. MAC per case excludes indexing and activation. This is an unrolled equilibrium mechanism probe.

Exploratory diagnostic via PYTHONPATH=source python tests/basins.py replays unchanged fits. Across clean mirror runs, 216 of 1136 jointly converged same-symbol task pairs ended within .001 max distance. Clean raw accuracy averaged 53.39% at step 12 and 32.29% at the audit endpoint. Coincident states can also be appropriate when two permutations agree. No change to the gate.
