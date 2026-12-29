# Two-axis Monarch roles
PA24 motivates alternating block-diagonal maps and permutations along both axes. This is a bidirectional linear mixer primitive. Every axis uses four blocks, a reshape-transpose shuffle and four more blocks. The compact variants share these weights, optionally inserting position-in-block scales or rotations before the shuffle. Dense control uses separate sequence and feature matrices per role. All variants predict a soft distribution over features. Timings include transforms and reshapes. MACs count linear products.

Run PYTHONPATH=source python source/bench.py development then fresh with CPU PyTorch.
