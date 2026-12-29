# MA-182
H kronecker inverse binding recovers aligned outputs below 1e-6 NMSE at <=40% of untied bytes and improves hard tying by .1.
T [182011, 182012, 182013]. Known kronecker keys, aligned NMSE 7.19e-14 vs tied 0.746, 8320 vs 32896 B. Private NMSE 0.7515. Dense equivalent. Unbinding NMSE 3.05e-14. Aligned (NMSE, microseconds) {'complex': (0.746, 306.98), 'correlation': (0.751, 897.04), 'dense': (8.88e-14, 206.17), 'hadamard': (0.743, 362.36), 'kronecker': (7.19e-14, 226.97), 'map': (0.744, 544.99), 'permutation': (0.749, 594.32), 'rank1': (0.668, 155.92), 'sign': (0.755, 104.57), 'tied': (0.746, 52.05), 'untied': (8.75e-14, 50.6)}.
D PROMISING for planted structure only.
C The known inverse removes the planted transform. A seeded dense matrix does the same at equal storage with a 65536 B reconstructed cache.
U Learned keys, overlapping bundles and independent capacity remain open.
