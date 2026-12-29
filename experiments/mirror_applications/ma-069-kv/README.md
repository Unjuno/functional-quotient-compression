# MA-069 int8 expansion
Run PYTHONPATH=source python -m unittest discover -s tests and python source/cache.py development then fresh with NumPy, SciPy and one BLAS thread.
MA-062 with physical cache quantization before expansion. A sequence stores a header and one scale per bank for each of K and V. The analytical folded export consumes the same dequantized tensors. Independent projections test failure of the supplied templates without refitting. Timing covers dequantization and score, while MACs count dense products only. Persistent bytes exclude temporary arrays.
