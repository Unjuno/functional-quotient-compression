# MA-270
H Pair scale plus rotation reduces aligned residual NMSE >=5% vs all shared controls, within 10% of full at <=40% bytes and improves over collapsed role by >=5%.
T [270011, 270012, 270013]. Residual NMSE Mirror 0.08516, gain 0.08749, tied 0.09925, full 0.11078. 1/3 wins vs all. 3008 vs 9536 B. IA3 0.08610, collapse 0.10640. Means (aligned NMSE, stress NMSE, aligned collapse NMSE, aligned ms per 1024 inputs) {'full': (0.11078, 0.26792, 0.25475, 1.76131), 'gain': (0.08749, 0.37379, 0.10207, 2.25115), 'ia3': (0.0861, 0.35843, 0.10501, 1.84023), 'mirror': (0.08516, 0.36078, 0.1064, 2.9142), 'tied': (0.09925, 0.37722, 0.09925, 1.85752)}.
D NOT ESTABLISHED on CPU.
C Router learning and shared basis drift can mask the effect of expert codes.
U Near convergence, language modeling, larger expert banks.
