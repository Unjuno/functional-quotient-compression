# MA-165
H 64 exceptions per nonreference role match independent int4 NMSE within .005 and beat same-byte rank one by .01.
T [165011, 165012, 165013]. Aligned activation NMSE 0.0110565, excess -0.001479, gain 0.04398 vs rank1. 3200 vs independent 9344 B. Aligned NMSE at 16 and 128 exceptions 0.026348, 0.010529. Private NMSE 0.3758 vs full 0.015941. Aligned decode microseconds {'mirror': 47.53, 'full': 88.24, 'tied': 29.35, 'rank1': 59.91, 'few': 54.99, 'many': 65.02}.
D PROMISING on aligned.
C Standard sparse corrections are equivalent. Large private weights inflate independent row scales.
U Learned weight distributions and fused low-bit kernels.
