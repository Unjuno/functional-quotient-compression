# Tucker attention roles
PA35 motivates a shared matrix bank, PA07 motivates auditing Q and K directionality. Free Tucker has 12 four-value coefficient vectors. Product and additive variants use four head and three role vectors. Matched initial effective weights for these two arms. Tying keeps only head vectors. Asymmetry is the Frobenius norm ratio of the raw score minus transpose to the raw score. Replace K with Q after training and compare loss. Independently repeat the best single output head. Store full KV activations for measurement, with no cache compression claim.

Run PYTHONPATH=source python source/bench.py development then fresh with CPU PyTorch. Timing includes reconstructing all weights and dense attention.
