# MA-200 post-hoc gradient check

For a supplied base and an exactly pair-rotated teacher, the pair contribution to squared loss is proportional to twice the pair energy times one minus the cosine of the angle error. The metric in source/train.py divides out the derivative's energy factor, leaving the sine of the error. This removes input-scale fluctuations in the aligned condition. Independent teachers do not satisfy this identity.

From ma-200-continual run PYTHONPATH=source python check_identity.py. Maximum absolute discrepancy across all angles on the first batch of each of four tasks per fresh seed follows. This explanatory check did not change the primary decision.

200011 1.7881393432617188e-07
200012 1.1920928955078125e-07
200013 1.1920928955078125e-07
