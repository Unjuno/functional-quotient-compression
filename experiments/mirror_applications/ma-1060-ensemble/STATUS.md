# MA-1060
H Mixing narrow and wide forecast distributions by confidence improves calibration over temperature.
T 106001–3, 768 one-step forecasts. CRPS native .53583, global mixture .53455, regime mixture .53314, empirical .53349, temperature .53243. Mixture WQL .54361 and ECE .03162 vs temperature .54288 and .02376. No crossings. Both 29,488,895 B. Shared pipeline 1.773 s, additional mixture decoding .308 s vs temperature .000146 s per seed.
D FAIL. Temperature wins at identical storage. MA-1054 failed by equivalence, here the mixture is distinct but less accurate.
C A scale mixture increases symmetric tail flexibility while missing asymmetric errors. Numerical inversion increases cost.
U Natural distribution shifts, asymmetric mixtures, optimized inversion and longer horizons.
