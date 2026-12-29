# Activation scales and logical experts
PA19 motivates diagonal feed-forward activation gains. Keep a learned top-one softmax router and selected probability multiplier. After ReLU apply channel gains, pair gains, or pair gains plus rotations. IA3 and Mirror have equal storage. Full uses independent FFNs. Compact arms start identically. Force each expert ID across held-out inputs while preserving confidence, taking the lowest loss as the collapse diagnostic. This measures role utility conditional on the router.

Run PYTHONPATH=source python source/bench.py development then fresh with CPU PyTorch. MACs cover the router and one selected expert. Timing includes indexing and view transforms. No language modeling claim.
