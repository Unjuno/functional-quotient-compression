# MA-243
H Rank 3 router with tied rotated experts reduces aligned mean held-out residual NMSE by 5% vs both tying and pair gain while within 10% of low rank full at <=60% bytes.
T [243011, 243012, 243013]. Residual NMSE Mirror 0.38521, gain 0.39041, tied 0.38779, lowrank 0.35698. 2/3 wins vs both. 10208 vs 28064 B. Means (aligned NMSE, stress NMSE, aligned peak route share, aligned ms per 1024) {'gain': (0.39041, 0.39673, 0.2819, 3.15259), 'independent': (0.39072, 0.40288, 0.13574, 2.99946), 'lowrank': (0.35698, 0.38784, 0.19661, 2.71601), 'mirror': (0.38521, 0.3942, 0.31413, 3.09506), 'tied': (0.38779, 0.39676, 0.32324, 2.59818)}.
D NOT ESTABLISHED on CPU.
C Shared teacher structure and hard router optimization can dominate the expert parameterization.
U Near convergence, language modeling, routing robustness and larger sparse pools.
