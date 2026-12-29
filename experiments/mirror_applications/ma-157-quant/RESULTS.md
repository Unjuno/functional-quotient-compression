# MA-157
H Gained shared codebook matches independent scalar quantization within .005 activation NMSE at fewer bytes and beats same-byte offsets by .01.
T [157011, 157012, 157013]. Aligned activation NMSE 0.0103178, excess 0, gain 0.3367 vs offset. 2256 vs independent 8576 B. Private NMSE 0.75235 vs full 0.010717. Aligned decode microseconds {'mirror': 57.67, 'full': 164.02, 'tied': 47.51, 'offset': 51.27, 'rank1': 82.97, 'tables': 87.16}.
D PROMISING on aligned.
C Scalar Lloyd coding commutes with positive rescaling. Ordinary gain coding is identical.
U Learned weight distributions and fused low-bit kernels.
