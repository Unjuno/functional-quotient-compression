# MA-358 | Iterated key retrieval

PA44 links modern Hopfield updates to soft attention. Each additional step replaces the query with the current convex combination of keys. The final distribution mixes codes which modulate input channels. Equal key norms and a uniform prior imply posterior logits proportional to query-key dot products divided by noise variance. This oracle is reported alongside a fixed-temperature control.

Run python source/bench.py development then fresh with CPU PyTorch. Timing includes retrieval and prediction. MACs count all dense matrix products, including one-hot mixing. No optimization updates. Top-one ties use the first index. Entropy uses natural logarithms. The header pays for the retrieval rule and inverse temperature.
