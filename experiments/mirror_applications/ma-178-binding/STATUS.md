# MA-178
H hadamard inverse binding recovers aligned outputs below 1e-6 NMSE at <=40% of untied bytes and improves hard tying by .1.
T [178011, 178012, 178013]. Known hadamard keys, aligned NMSE 1.04e-13 vs tied 0.7476, 8320 vs 32896 B. Private NMSE 0.7506. Dense equivalent. Unbinding NMSE 6.26e-14. Aligned (NMSE, microseconds) {'complex': (0.741, 277.48), 'correlation': (0.771, 928.39), 'dense': (7.64e-14, 218.58), 'hadamard': (1.04e-13, 330.39), 'map': (0.739, 552.29), 'permutation': (0.764, 455.21), 'rank1': (0.664, 171.9), 'sign': (0.744, 88.05), 'tied': (0.748, 59.68), 'untied': (8.08e-14, 33.99)}.
D PROMISING for planted structure only.
C The known inverse removes the planted transform. A seeded dense matrix does the same at equal storage with a 65536 B reconstructed cache.
U Learned keys, overlapping bundles and independent capacity remain open.
