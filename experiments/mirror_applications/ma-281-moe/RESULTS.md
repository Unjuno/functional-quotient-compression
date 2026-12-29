# MA-281
H Pair scale plus rotation reduces aligned residual NMSE >=5% vs both tied and gain, within 10% of full and independent Kronecker at <=40% bytes and improves over collapsed role by >=5%.
T [281011, 281012, 281013]. Residual NMSE Mirror 0.26842, gain 0.27146, tied 0.26350, full 0.13678. 1/3 wins vs both. 768 vs 8576 B. Kron 0.24786, collapse 0.29521. Means (aligned NMSE, stress NMSE, aligned collapse NMSE, aligned ms per 1024 inputs) {'full': (0.13678, 0.29, 0.21692, 1.39886), 'gain': (0.27146, 0.83434, 0.29001, 1.75729), 'kron': (0.24786, 0.72475, 0.24722, 1.53419), 'mirror': (0.26842, 0.83148, 0.29521, 1.60785), 'tied': (0.2635, 0.86025, 0.2635, 1.42407)}.
D FAIL on CPU.
C Router learning and shared basis drift can mask the effect of expert codes.
U Near convergence, language modeling, larger expert banks.
