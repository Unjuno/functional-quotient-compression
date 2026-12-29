# MA-164
H One centroid under coordinate reflections retains explicit VQ NMSE within .005 and improves equal-byte coordinate means by .01.
T [164011, 164012, 164013]. Aligned activation NMSE 0.00132587, excess 5.275e-06, gain -3.61e-07 vs binary. 2192 vs explicit 2432 B. Private NMSE 0.17788 vs full 0.0012985. Aligned decode microseconds {'mirror': 113.91, 'full': 91.88, 'scalar': 127.1, 'binary': 92.56, 'rank1': 172.02, 'lloyd': 109.54}.
D FAIL on aligned.
C Coordinatewise binary quantization represents the same sign patterns. The 16 outputs are constrained by four magnitudes.
U Learned weight distributions and fused low-bit kernels.
