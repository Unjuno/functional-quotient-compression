# MA-162
H Shared block codes with private scales preserve aligned independent NMSE within .005 at fewer bytes and beat equal-byte block offsets by .01.
T [162011, 162012, 162013]. Aligned activation NMSE 0.0123198, excess 0, gain 0.4723 vs offset. 3200 vs independent 9344 B. Half NMSE 0.0123193 at 2688 B. Private NMSE 1.5506 vs full 0.011911. Aligned decode microseconds {'mirror': 49.02, 'full': 71.58, 'tied': 36.51, 'offset': 53.61, 'rank1': 73.94, 'half': 77.67}.
D PROMISING on aligned.
C Ordinary symmetric quantization preserves codes under positive row scaling. Reduced scale precision further saves bytes.
U Learned weight distributions and fused low-bit kernels.
