# MA-175
H sign inverse binding recovers aligned outputs below 1e-6 NMSE at <=40% of untied bytes and improves hard tying by .1.
T [175011, 175012, 175013]. Known sign keys, aligned NMSE 0 vs tied 0.7583, 8320 vs 32896 B. Private NMSE 0.7537. Dense equivalent. Unbinding NMSE 0. Aligned (NMSE, microseconds) {'complex': (0.587, 293.6), 'correlation': (0.742, 857.22), 'dense': (0.0, 204.72), 'hadamard': (0.737, 345.51), 'map': (0.752, 520.47), 'permutation': (0.748, 449.14), 'rank1': (0.671, 162.33), 'sign': (0.0, 98.12), 'tied': (0.758, 76.19), 'untied': (0.0, 69.31)}.
D PROMISING for planted structure only.
C The known inverse removes the planted transform. A seeded dense matrix does the same at equal storage with a 65536 B reconstructed cache.
U Learned keys, overlapping bundles and independent capacity remain open.
