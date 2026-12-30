# MA-537

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy with CPU PyTorch and NumPy.

Each input is a noisy mixture of three rows of a fixed dictionary. Target intervention uses those coefficients on a second dictionary. All methods decode at most three positive scores with that same second dictionary. Recall counts true active atoms recovered. Training sees only decoded targets, with identical batch indices. The input dictionary is available for initialization. Linear and softmax start at correlation scores. MLP starts random. Tied and untied start at the same three iterations of nonnegative shrinkage. Untied trains separate matrices. ISTA uses the known input dictionary and penalty .05 without learning.

Payload includes mode, shapes, decoder and inference tensors. MAC counts per input cover matrix products excluding activation, selection, and ISTA step-size computation. Median timing includes all of those, with loaded parameters and 1024 queries. The synthetic decoder does not measure downstream LM effects.
