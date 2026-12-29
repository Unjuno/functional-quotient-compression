# MA-134
H Quantile reuse preserves exact joint law and speeds fresh residual sampling by 5% at equal bytes.
T [134011, 134012, 134013]. Aligned TV 3.115e-17, 1.0024x fresh residual throughput at 8320 B each. Acceptance 57.662%. Private throughput ratio 0.9680. Aligned tokens/s {'mirror': 2757039, 'ptp': 4930368, 'ar': 4967111, 'full': 2355367, 'mtp': 1980326, 'fresh': 2750560}.
D NOT ESTABLISHED on aligned.
C Rescaling and gathering rejected uniforms costs time even though it saves random draws. Direct sampling bypasses correction entirely.
U Timing variance, fused kernels and trained model latency.
