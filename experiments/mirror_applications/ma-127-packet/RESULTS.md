# MA-127
H Scalar interpolation preserves aligned joint NLL within .001 at fewer bytes than explicit branch law and beats pooled and hard two-prototype by .001.
T [127011, 127012, 127013]. Aligned excess 2.2204e-15 vs explicit, gain 0.050143 vs best pooled or hard, 4516 vs 5252 B. Private excess 0.53443, TV 0.33272, valid 100.000%. Aligned tokens/s {'mirror': 5534003, 'ptp': 5499027, 'ar': 4227717, 'pooled': 5200898, 'mtp': 4841504, 'hard': 6829817}.
D PROMISING on aligned.
C Ordinary convex interpolation is identical. Aligned teacher laws lie on a line by construction.
U Learned branches, richer mixtures and LM latency.
