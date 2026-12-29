# MA-174
H complex inverse binding recovers aligned outputs below 1e-6 NMSE at <=40% of untied bytes and improves hard tying by .1.
T [174011, 174012, 174013]. Known complex keys, aligned NMSE 1.68e-14 vs tied 0.7568, 8320 vs 32896 B. Private NMSE 0.7536. Dense equivalent. Unbinding NMSE 3.12e-15. Aligned (NMSE, microseconds) {'complex': (1.68e-14, 290.98), 'correlation': (0.766, 982.7), 'dense': (1.68e-14, 229.38), 'hadamard': (0.735, 403.97), 'map': (0.742, 549.68), 'permutation': (0.746, 521.96), 'rank1': (0.68, 141.95), 'sign': (0.595, 88.84), 'tied': (0.757, 45.78), 'untied': (4.51e-14, 45.83)}.
D PROMISING for planted structure only.
C The known inverse removes the planted transform. A seeded dense matrix does the same at equal storage with a 65536 B reconstructed cache.
U Learned keys, overlapping bundles and independent capacity remain open.
