# MA-131
H Joint latent and factored rule export matches full within .001 joint NLL at smaller bytes and improves both one-factor ablations by .01.
T [131011, 131012, 131013]. Aligned excess 0 vs explicit, gain 9.4545 vs best latent or rule, 5316 vs 5504 B. Private excess 12.005, TV 0.62778, valid 42.392%. Aligned tokens/s {'mirror': 6294239, 'ptp': 5348708, 'ar': 4872865, 'latent': 5847141, 'mtp': 4439155, 'rule': 9905395}.
D PROMISING on aligned.
C Ordinary additive coding is identical. The ablations remove necessary information on the constructed teacher. This does not establish a synergy on learned tasks.
U Learned branches, richer mixtures and LM latency.
