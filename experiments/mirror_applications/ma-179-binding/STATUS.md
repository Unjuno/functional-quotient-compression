# MA-179
H walsh inverse binding recovers aligned outputs below 1e-6 NMSE at <=40% of untied bytes and improves hard tying by .1.
T [179011, 179012, 179013]. Known walsh keys, aligned NMSE 6.68e-14 vs tied 0.7143, 8320 vs 32896 B. Private NMSE 0.75. Dense equivalent. Unbinding NMSE 2.81e-14. Aligned (NMSE, microseconds) {'complex': (0.741, 234.19), 'correlation': (0.759, 1801.37), 'dense': (7.65e-14, 176.31), 'hadamard': (1.03e-13, 365.32), 'map': (0.755, 545.88), 'permutation': (0.765, 505.36), 'rank1': (0.627, 134.76), 'sign': (0.737, 112.54), 'tied': (0.714, 66.74), 'untied': (7.98e-14, 65.79), 'walsh': (6.68e-14, 5062.3)}.
D PROMISING for planted structure only.
C The known inverse removes the planted transform. A seeded dense matrix does the same at equal storage with a 65536 B reconstructed cache.
U Learned keys, overlapping bundles and independent capacity remain open.
