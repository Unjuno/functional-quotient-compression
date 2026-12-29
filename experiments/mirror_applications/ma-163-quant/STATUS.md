# MA-163
H Packed cluster remaps preserve independent NMSE within .005 and beat equal-byte affine correction by .01.
T [163011, 163012, 163013]. Aligned activation NMSE 0.000117626, excess 7.219e-07, gain 0.6886 vs affine. 2272 vs role tables 2432 and independent 8576 B. Private NMSE 0.75048 vs full 0.00011737. Aligned decode microseconds {'mirror': 125.98, 'full': 157.84, 'tied': 46.34, 'affine': 61.74, 'rank1': 107.24, 'tables': 115.85}.
D PROMISING on aligned.
C Ordinary index remapping is identical. Most savings come from sharing assignments.
U Learned weight distributions and fused low-bit kernels.
