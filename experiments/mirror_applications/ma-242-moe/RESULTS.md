# MA-242
H Path shared router with tied rotated experts reduces aligned mean held-out residual NMSE by 5% vs both tying and pair gain while within 10% of Path full at <=60% bytes.
T [242011, 242012, 242013]. Residual NMSE Mirror 0.23728, gain 0.23017, tied 0.23910, Path 0.20029. 1/3 wins vs both. 10112 vs 27968 B. Means (aligned NMSE, stress NMSE, aligned adjacent agreement, aligned ms per 1024) {'gain': (0.23017, 0.31102, 0.84798, 9.89351), 'independent': (0.19306, 0.23623, 0.27653, 7.62792), 'mirror': (0.23728, 0.31605, 0.84375, 9.74539), 'path': (0.20029, 0.23896, 0.8304, 8.31169), 'tied': (0.2391, 0.31996, 0.83675, 6.86179)}.
D FAIL on CPU.
C Shared teacher structure and hard router optimization can dominate the expert parameterization.
U Near convergence, language modeling, routing robustness and larger sparse pools.
