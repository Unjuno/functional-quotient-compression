# MA-340
H C4 logit shifts cut aligned joint NLL by .05 vs learned embedding and untied heads, within .02 of explicit permutation tying, at <=35% untied bytes. Valid path and coverage >=.85.
T [340011, 340012, 340013]. Joint NLL C4 1.80150, full 1.88887, embedding 2.06808, table 1.80150. Coverage 0.9225, stress 0.1894. 560 vs full 1856 B. Means (aligned NLL, stress NLL, validity, coverage, bytes, ms per 1024 contexts) {'embed': (2.068083, 2.261346, 0.738932, 0.738932, 3440, 0.27206), 'full': (1.888869, 1.89799, 0.898763, 0.898763, 1856, 0.021635), 'mirror': (1.801499, 3.872628, 0.922526, 0.922526, 560, 0.125922), 'table': (1.801499, 3.872628, 0.922526, 0.922526, 576, 0.161166), 'tied': (4.234645, 3.83509, 0.110026, 0.027507, 560, 0.023943)}.
D PROMISING on CPU.
C The known permutation table implements identical sharing. Aligned tasks encode this exact prior.
U Unknown symmetries and natural language generation.
