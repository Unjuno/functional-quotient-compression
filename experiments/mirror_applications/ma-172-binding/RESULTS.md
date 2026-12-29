# MA-172
H correlation inverse binding recovers aligned outputs below 1e-6 NMSE at <=40% of untied bytes and improves hard tying by .1.
T [172011, 172012, 172013]. Known correlation keys, aligned NMSE 6.36e-14 vs tied 0.7412, 8320 vs 32896 B. Private NMSE 0.75. Dense equivalent. Unbinding NMSE 2.31e-14. Aligned (NMSE, microseconds) {'complex': (0.75, 256.6), 'correlation': (6.36e-14, 905.94), 'dense': (8.68e-14, 169.47), 'hadamard': (0.753, 402.0), 'map': (0.751, 512.44), 'permutation': (0.737, 466.96), 'rank1': (0.664, 141.67), 'sign': (0.748, 80.65), 'tied': (0.741, 34.3), 'untied': (8.55e-14, 49.47)}.
D PROMISING for planted structure only.
C The known inverse removes the planted transform. A seeded dense matrix does the same at equal storage with a 65536 B reconstructed cache.
U Learned keys, overlapping bundles and independent capacity remain open.
