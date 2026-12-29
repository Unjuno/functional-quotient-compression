# MA-324
H Middle pair rotations and scales improve aligned NLL by .003 vs both gains and tied, within .01 of independent TT and GQA at <=50% independent TT bytes. Best single head costs >=.003.
T [324011, 324012, 324013]. Soft NLL rotation 3.30422, gain 3.30358, independent TT 3.29338. single head penalty 0.01228. 992 vs TT 2048 B. Means (aligned NLL, stress NLL, score asymmetry, single-head NLL, ms per 768 tokens, KV bytes) {'full': (3.288941, 3.207983, 1.2747, 3.306742, 1.817715, 196608), 'gain': (3.303577, 3.428851, 1.284612, 3.313992, 1.878972, 196608), 'gqa': (3.294838, 3.346839, 1.265744, 3.303895, 1.62476, 196608), 'mirror': (3.30422, 3.42751, 1.278934, 3.316505, 2.066604, 196608), 'tied': (3.31247, 3.447524, 1.317049, 3.31247, 2.023676, 196608), 'tt': (3.293381, 3.376208, 1.26977, 3.307596, 1.871899, 196608)}.
D FAIL on CPU.
C Shared outer factors favor TT. Initialization and nonconvex training may obscure representational quality.
U Pretrained models and near convergence.
