# Cyclic column phases
PA29 equation 9 moves the rank-four identity selector to the next block at each reset. We use unit scaling and row-vector inputs, so input columns correspond to stored rows. Each task-private chain fits a fresh block, freezing earlier blocks. Cyclic arms share one chain and use supplied offsets. Composing shifts adds offsets modulo four. Output pair scales or angles are fixed after the first phase. Compare identical matrix fitting budgets per phase. Timing includes rebuilding dense residuals, with zero padding for missing blocks. MAC count covers dense application.

Run PYTHONPATH=source python source/bench.py development then fresh with CPU PyTorch.
