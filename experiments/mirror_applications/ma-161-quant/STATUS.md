# MA-161
H Sharing high planes retains aligned independent activation NMSE within .005 and beats equal-byte shared low planes by .01.
T [161011, 161012, 161013]. Aligned activation NMSE 0.00247349, excess 0, gain 0.0869 vs low. 5248 vs independent 8320 B. Private NMSE 1.4341 vs full 0.0024952. Aligned decode microseconds {'mirror': 122.94, 'full': 113.73, 'tied': 157.92, 'low': 482.1, 'rank1': 199.11, 'three': 117.03}.
D PROMISING on aligned.
C Ordinary plane packing is equivalent. The aligned generator fixes the shared high bits exactly.
U Learned weight distributions and fused low-bit kernels.
