# MA-123
H Permuted independent heads retain aligned MTP NLL within .001 at lower bytes and joint validity within .01 of shared draw.
T [123011, 123012, 123013]. Aligned excess 0 vs MTP at 4240 vs 8320 B, valid 13.326% vs coupled 100.000% at equal bytes. Private coupled valid 11.629%. Aligned tokens/s {'mirror': 3073680, 'ptp': 4617563, 'ar': 3023736, 'coupled': 5794065, 'mtp': 3042839, 'tied': 2720482}.
D FAIL for joint gate.
C Independent draws coincide with probability sum of squared first-token probabilities. A shared draw restores dependence without extra storage on aligned permutations.
U Learned heads and end-to-end throughput.
