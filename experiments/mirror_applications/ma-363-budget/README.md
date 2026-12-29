# MA-363 | Sparse gated residuals

PA49 motivates fixed top-k capacity. Fit one router to teacher selection masks. Freeze it for all amplitude comparisons. Only the selected half enters the sparse FFN. Hard uses unit amplitude, constant fits a scalar and clip fits a bounded affine function. Mirror fits a sigmoid of the affine score. Dense sigmoid runs on every token.

Run python source/bench.py development then fresh on CPU PyTorch. The 128-byte header and all inference tensors are charged. Dense flip is zero because every token is active. MACs count router and FFN projections. Timing includes selection, activation and indexed updates. The aligned teacher uses the candidate amplitude family. Stress uses a binary teacher.
