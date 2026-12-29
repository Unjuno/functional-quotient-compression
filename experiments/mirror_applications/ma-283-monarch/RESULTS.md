# MA-283
H Inter-block rotations lower aligned mean soft NLL by .003 vs tying and pair gains and stay within .02 of independent Monarch at <=50% bytes.
T [283011, 283012, 283013]. Soft NLL Mirror 2.45348, gain 2.55977, tied 2.36133, independent Monarch 2.28932. 0/3 wins vs both. 1408 vs 4224 B. Means (aligned NLL, stress NLL, aligned ms per 8192 tokens, tokens/s) {'dense': (2.26781, 2.37671, 0.24121, 33987082.74257), 'full': (2.28932, 2.40828, 2.3041, 3668914.60734), 'gain': (2.55977, 2.72762, 4.03758, 2082954.83754), 'mirror': (2.45348, 2.7358, 5.70961, 1449532.26722), 'tied': (2.36133, 2.76183, 2.5396, 3299183.3857)}.
D FAIL on CPU.
C Independent block noise may require degrees of freedom beyond local rotations.
U Longer sequences, causal use and optimized kernels.
