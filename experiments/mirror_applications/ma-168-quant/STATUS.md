# MA-168
H Row signs preserve aligned routed NMSE within .005 of independent at fewer bytes and beat equal-byte output signs by .01.
T [168011, 168012, 168013]. Aligned activation NMSE 0.0112258, excess -0.0003368, gain 0.3789 vs gain. 2944 vs independent 9344 B. Activation NMSE 0.0112258 at 2944 B. Private NMSE 1.3396 vs full 0.011464. Aligned decode plus forward microseconds {'mirror': 372.77, 'full': 365.65, 'tied': 333.58, 'gain': 292.65, 'rank1': 390.86, 'activation': 1416.33}.
D PROMISING on aligned.
C Output rotation is equivalent and shares one matrix product across four outputs.
U Learned weight distributions and fused low-bit kernels.
