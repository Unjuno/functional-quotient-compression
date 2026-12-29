# MA-159
H Rank one centroid bias preserves independent NMSE within .001 at fewer bytes and improves equal-byte quadratic role calibration by .001.
T [159011, 159012, 159013]. Aligned activation NMSE 1.8658e-05, excess 3.629e-08, gain 0.004242 vs poly. 8464 vs independent 8576 B. Private NMSE 0.035427 vs full 1.6771e-05. Aligned decode microseconds {'mirror': 165.17, 'full': 173.13, 'tied': 112.66, 'poly': 180.75, 'rank1': 160.4, 'joint': 110.91}.
D PROMISING on aligned.
C Ordinary SVD is identical. Independent index bytes dominate total cost.
U Learned weight distributions and fused low-bit kernels.
