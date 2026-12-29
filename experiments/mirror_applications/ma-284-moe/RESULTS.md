# MA-284
H Monarch residual reduces aligned residual NMSE >=5% vs tied, BOFT and low rank, within 10% of full at <=41% bytes and improves over collapsed role by >=5%.
T [284011, 284012, 284013]. Residual NMSE Mirror 0.11306, rank 0.10927, tied 0.11931, full 0.13299. 0/3 wins vs all. 3456 vs 8576 B. BOFT 0.11154, collapse 0.14790. Means (aligned NMSE, stress NMSE, aligned collapse NMSE, aligned ms per 1024 inputs) {'boft': (0.11154, 0.4532, 0.15834, 2.92021), 'full': (0.13299, 0.30836, 0.26266, 1.37076), 'mirror': (0.11306, 0.44834, 0.1479, 1.73022), 'rank': (0.10927, 0.44577, 0.14886, 1.70544), 'tied': (0.11931, 0.4703, 0.11931, 1.25985)}.
D FAIL on CPU.
C Router learning and shared basis drift can mask the effect of expert codes.
U Near convergence, language modeling, larger expert banks.
