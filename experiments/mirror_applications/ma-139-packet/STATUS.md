# MA-139
H Four shared latent distributions plus shifts preserve joint NLL within .001 of explicit and beat unshifted four-centroid quantization by .01 at lower bytes than explicit.
T [139011, 139012, 139013]. Aligned excess 4.6629e-15 vs explicit, gain 0.074158 vs best single or hard, 336 vs 1168 B. Private excess 0.045961, TV 0.10459, valid 100.000%. Aligned tokens/s {'mirror': 31052506, 'ptp': 29957507, 'ar': 16280388, 'single': 29817317, 'mtp': 3313026, 'hard': 39782513}.
D PROMISING on aligned.
C Rotation-aware vector quantization is identical. Exact row deduplication costs 464 B aligned and preserves all laws. Byte indices are not bit packed.
U Learned branches, richer mixtures and LM latency.
