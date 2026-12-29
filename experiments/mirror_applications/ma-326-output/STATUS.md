# MA-326
H Middle pair rotations and scales improve aligned NLL by .003 vs both gains and tied, within .01 of independent TT at <=75% independent TT bytes. Best single head costs >=.003.
T [326011, 326012, 326013]. Soft NLL rotation 2.02274, gain 2.02801, independent TT 2.00381. single head penalty 0.03529. 1504 vs TT 2048 B. Means (aligned NLL, stress NLL, single-head NLL, microseconds per token, payload bytes) {'embed': (5.18252, 5.199215, 5.18252, 12.708001, 1152), 'full': (2.001283, 2.260605, 2.052936, 11.611668, 5248), 'gain': (2.028006, 2.714706, 2.06044, 50.512666, 1504), 'mirror': (2.022743, 2.713779, 2.058032, 101.376332, 1504), 'tied': (2.045709, 2.741749, 2.045709, 37.661666, 1376), 'tt': (2.00381, 2.602925, 2.060333, 41.899001, 2048)}.
D NOT ESTABLISHED on CPU.
C Shared outer factors favor TT. Initialization and nonconvex training may obscure representational quality.
U Pretrained models and near convergence.
