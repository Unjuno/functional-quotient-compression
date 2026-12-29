# MA-246
H Pair rotation within shared rank 4 LoRA lowers aligned NMSE >=5% vs gain and tying, within 10% of generic hypernetwork at <=50% of its bytes.
T [246011, 246012, 246013]. Residual NMSE Mirror 0.17134, gain 0.18113, tied 0.26990, hyper 0.10108. 2/3 wins vs both. 768 vs 4960 B. Means (aligned NMSE, stress NMSE, aligned step 50 NMSE, aligned ms per 2048) {'gain': (0.18113, 0.88843, 0.27477, 0.0461), 'hyper': (0.10108, 0.59443, 0.21529, 0.05401), 'independent': (0.0009, 0.00032, 0.12912, 0.02465), 'mirror': (0.17134, 0.88819, 0.26906, 0.09976), 'tied': (0.2699, 0.96748, 0.31358, 0.02093)}.
D NOT ESTABLISHED on CPU.
C Shared teacher structure and generator optimization can dominate the expert parameterization.
U Near convergence, language modeling, larger adapter banks and generator width sensitivity.
