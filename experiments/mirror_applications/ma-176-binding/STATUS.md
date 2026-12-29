# MA-176
H permutation inverse binding recovers aligned outputs below 1e-6 NMSE at <=40% of untied bytes and improves hard tying by .1.
T [176011, 176012, 176013]. Known permutation keys, aligned NMSE 0 vs tied 0.7441, 8320 vs 32896 B. Private NMSE 0.7558. Dense equivalent. Unbinding NMSE 0. Aligned (NMSE, microseconds) {'complex': (0.752, 330.16), 'correlation': (0.742, 986.27), 'dense': (0.0, 242.99), 'hadamard': (0.752, 404.93), 'map': (0.782, 708.52), 'permutation': (0.0, 721.58), 'rank1': (0.669, 193.82), 'sign': (0.745, 80.03), 'tied': (0.744, 48.8), 'untied': (3.58e-14, 68.22)}.
D PROMISING for planted structure only.
C The known inverse removes the planted transform. A seeded dense matrix does the same at equal storage with a 65536 B reconstructed cache.
U Learned keys, overlapping bundles and independent capacity remain open.
