# MA-166
H Shared factors retain independent rank-four activation NMSE within .005 and beat equal-byte additive coefficients by .01.
T [166011, 166012, 166013]. Aligned activation NMSE 0.00907204, excess 0, gain 0.4845 vs offset. 3488 vs independent 6528 B. Packed NMSE 0.00907204 at 3458 B. Private NMSE 0.32204 vs full 0.0090923. Aligned decode microseconds {'mirror': 59.0, 'full': 65.74, 'base': 35.68, 'offset': 65.32, 'rank1': 84.6, 'packed': 74.53, 'shared': 38.05}.
D PROMISING on aligned.
C Ordinary diagonal gating with packed signs gives identical outputs at fewer bytes.
U Learned weight distributions and fused low-bit kernels.
