# MA-169
H Centroid gains preserve aligned NMSE within .005 of independent PQ and beat equal-byte scalar offsets by .01 at fewer bytes.
T [169011, 169012, 169013]. Aligned activation NMSE 0.00056084, excess 4.913e-05, gain 0.1617 vs offset. 1792 vs independent 5248 B. Refit NMSE 0.000511708 at 4480 B. Private NMSE 0.73796 vs full 0.00083887. Aligned decode plus forward microseconds {'mirror': 337.13, 'full': 387.15, 'tied': 376.15, 'offset': 376.37, 'rank1': 323.88, 'refit': 350.07}.
D PROMISING on aligned.
C Standard scalar modulation of shared centroids fits the planted gains. No unique Mirror advantage.
U Learned weight distributions and fused low-bit kernels.
