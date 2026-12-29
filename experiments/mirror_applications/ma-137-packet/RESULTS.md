# MA-137
H Early exit limits mean TV to .01 and improves parallel throughput by 5% with lower bytes.
T [137011, 137012, 137013]. Aligned TV 0.0049875, gain 0.2308 vs static, 0.9099x direct throughput, 12488 vs 16512 B. Private TV 0.0000. Smoothed excess NLL 0.08029. Aligned tokens/s {'mirror': 5035087, 'ptp': 5533771, 'ar': 4796819, 'always': 6369293, 'mtp': 5749618, 'static': 6345258}.
D FAIL on aligned.
C Ordinary threshold routing is identical. The teacher supplies a high-confidence subset. Dropping tails makes raw cross entropy infinite.
U Confidence calibration and latency in learned models.
