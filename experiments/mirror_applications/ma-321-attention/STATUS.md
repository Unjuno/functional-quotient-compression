# MA-321
H Multiplicative QKV role and head coefficients lower aligned soft NLL by .003 vs additive and tied at <=95% Tucker bytes, within .01 of Tucker. Mean pre-mask asymmetry >.1 and Q=K collapse costs >=.003.
T [321011, 321012, 321013]. Soft NLL product 3.40277, additive 3.40604, free Tucker 3.39701. Q=K penalty 0.04673. 1392 vs Tucker 1472 B. Means (aligned NLL, stress NLL, score asymmetry, single-head NLL, ms per 768 tokens, KV bytes) {'add': (3.406036, 3.368903, 0.747946, 3.476385, 2.629768, 196608), 'free': (3.397007, 3.355393, 0.592532, 3.481691, 2.336194, 196608), 'full': (3.390354, 3.202459, 0.675846, 3.486583, 1.776849, 196608), 'mirror': (3.402773, 3.367468, 0.606504, 3.478021, 2.41737, 196608), 'tied': (3.425048, 3.383476, 0.0, 3.474521, 2.20222, 196608)}.
D PROMISING on CPU.
C Product teacher favors the chosen factorization. Initialization and nonconvex training may obscure representational quality.
U Pretrained models and near convergence.
