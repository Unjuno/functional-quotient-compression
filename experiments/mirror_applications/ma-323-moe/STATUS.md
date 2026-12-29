# MA-323
H Pair scale plus rotation reduces aligned residual NMSE >=5% vs both tied and gain, within 10% of full and independent TT at <=40% bytes and improves over collapsed role by >=5%.
T [323011, 323012, 323013]. Residual NMSE Mirror 0.42563, gain 0.44517, tied 0.44203, full 0.20608. 2/3 wins vs both. 1088 vs 8576 B. TT 0.39681, collapse 0.49255. Means (aligned NMSE, stress NMSE, aligned collapse NMSE, aligned ms per 1024 inputs and isolated contraction ms) {'full': (0.20608, 0.35298, 0.38734, 1.9195, 0.00043), 'gain': (0.44517, 0.80162, 0.49582, 2.02464, 0.04106), 'mirror': (0.42563, 0.80618, 0.49255, 2.05919, 0.08225), 'tied': (0.44203, 0.83487, 0.44203, 1.89642, 0.02282), 'tt': (0.39681, 0.64783, 0.53571, 2.03468, 0.02913)}.
D NOT ESTABLISHED on CPU.
C Router learning and shared basis drift can mask the effect of expert codes.
U Near convergence, language modeling, larger expert banks.
