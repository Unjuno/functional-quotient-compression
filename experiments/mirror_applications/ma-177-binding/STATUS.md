# MA-177
H map inverse binding recovers aligned outputs below 1e-6 NMSE at <=40% of untied bytes and improves hard tying by .1.
T [177011, 177012, 177013]. Known map keys, aligned NMSE 0 vs tied 0.7553, 8320 vs 32896 B. Private NMSE 0.7519. Dense equivalent. Unbinding NMSE 0. Aligned (NMSE, microseconds) {'complex': (0.753, 227.45), 'correlation': (0.759, 1673.79), 'dense': (0.0, 184.45), 'hadamard': (0.747, 343.5), 'map': (0.0, 524.16), 'permutation': (0.703, 502.62), 'rank1': (0.67, 118.91), 'sign': (0.747, 93.64), 'tied': (0.755, 39.14), 'untied': (3.46e-14, 42.7)}.
D PROMISING for planted structure only.
C The known inverse removes the planted transform. A seeded dense matrix does the same at equal storage with a 65536 B reconstructed cache.
U Learned keys, overlapping bundles and independent capacity remain open.
