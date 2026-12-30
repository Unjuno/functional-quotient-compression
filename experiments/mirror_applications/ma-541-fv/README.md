# MA-541

Use CPU PyTorch and NumPy. Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh from a scratch copy.

One recurrent block attends over state and operator tokens. A learned vector provides the operator input, with optional binary depth embeddings. No prompt extraction. Predict a discrete state and feed it back. All 128 primitive transitions receive 500 full batch updates. No composed program appears in training. Evaluate 64 schedules on 16 inputs each. Reverse reuses the fitted rank-four executor with reversed schedules. Order accuracy conditions on exact permutations disagreeing under reversal. The four-step audit changes both depth and schedule distribution.

The compact payload uses fixed architectures keyed by mode, contiguous FP32 parameters in module order or a byte table, and one copy of each schedule. Operator bytes include basis and codes. Depth embeddings are counted in executor bytes. MAC per program excludes normalization, softmax, nonlinearities and selection. Times cover all 1024 programs with loaded parameters. Table measures direct finite-domain execution and is a practical control for this fixture.
