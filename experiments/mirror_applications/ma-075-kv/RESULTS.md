# MA-075
H Frozen two-bank affine extension improves new-role excess NLL by .001 over nearest assignment without old-role logit drift or extra bytes.
T [75011, 75012, 75013]. Frozen affine extension vs hard excess 0.0086559 vs 0.015455. Cache 4224 vs 4224 B. Model 3216 B. GQA2 0.010187. Mean eval 0.898 vs hard 0.887 ms per 128 queries.
Aligned 3.7007e-15 vs 0.0086443. Private 0.017312 vs 0.022267.
D PROMISING against nearest assignment. Zero replay drift. Model grows 516 B per role including 4 B for KV.
C Ordinary affine projection. Clipping scores 0.006912 aligned and 0.017312 independent. Extrapolation helps only on the supplied line.
U Learned models, binary packed indices and optimized gather timings.
