# MA-362 | Nested Transformer budgets

PA49 motivates bounded compute and PA51 motivates training multiple widths together. Slice QKV, output and GELU FFN weights to use 1, 2 or 4 heads and 8, 16 or 32 hidden neurons. Mirror multiplies each residual branch by a budget-specific channel vector. Compare two scalar gains per budget, plain shared prefixes and three independent specialists trained on identical batches.

Run python source/bench.py development then fresh on CPU PyTorch. The model column is the entire deployable bank, charged once across all three budgets. Training seconds repeat for each budget. Per-token MACs count 128h projection, 128h FFN and 48h attention operations including masked positions. Timed forwards include normalization, slicing and pointwise operations. No cache. Quality measures residual prediction, averaged equally over budgets.
