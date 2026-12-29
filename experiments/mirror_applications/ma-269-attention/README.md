# K and V modulation by head
PA19 motivates scaling K and V activations. Fold these into shared projection columns for each forward, leaving Q tied. IA3 uses eight scales per head and projection. Mirror replaces them with four pair scales and four angles. Compare to only four scales, tying, and independent heads. All projections train jointly. Loss is cross entropy against synthetic teacher probabilities after concatenation. Repeat each head four times and take the lowest held-out loss as a favorable collapse diagnostic.

Run PYTHONPATH=source python source/bench.py development then fresh with CPU PyTorch. Dense MACs include effective projections and attention products. Timing includes materialization. No claim about pretrained IA3.
