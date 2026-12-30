# MA-568

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy with CPU PyTorch and NumPy.

Fit six score functions by regression on all teacher states. At evaluation each layer scores its own current tokens and gathers only the top eight per sequence for the fixed tanh residual. Compare full token paths, decision agreement, and normalized squared error relative to teacher residual energy. HHI is the sum of squared frequencies over the 64 possible paths. The aligned teacher matches the additive rank-two architecture. Independent routing removes that assumption.

All methods execute dense materialized scores at runtime. MAC per sequence counts six router and residual matrix products. Timing includes trajectory recording for 256 sequences, excludes load. The FP16 control stores the same untied solution and evaluates in FP32. No attention or learned backbone.
