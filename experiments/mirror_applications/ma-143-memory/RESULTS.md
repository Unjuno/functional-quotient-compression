# MA-143
H Episode offsets preserve joint entity and episode recall within .01 of full at half bytes and beat tied and VSA by .02.
T [143011, 143012, 143013]. Aligned recall 86.702% vs full 86.702%, gain 63.005% vs best simple, 33920 vs 163968 B. Fact recall 95.378%. Factorized joint 86.702%. Private recall 29.443% vs full 88.932%. Aligned queries/s {'mirror': 1050644, 'full': 1166281, 'factor': 2922503, 'tied': 3499420, 'map': 1038975, 'walsh': 967475}.
D PROMISING on aligned.
C Separate entity and episode argmax is exactly equivalent for additive offsets at fewer dot products.
U Learned correspondences, independent values and task recall.
