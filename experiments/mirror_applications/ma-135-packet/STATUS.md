# MA-135
H Confidence routing reduces TV by .02 vs fixed half split while staying within .01 of exact and improving direct throughput by 5%.
T [135011, 135012, 135013]. Aligned TV 0.0025, gain 0.2090 vs static, 1.1220x direct throughput, 6312 vs 8320 B. Private TV 0.3460. Smoothed excess NLL 0.03231. Aligned tokens/s {'mirror': 6035603, 'ptp': 5379361, 'ar': 4391647, 'modal': 10413913, 'mtp': 5254935, 'static': 6567539}.
D PROMISING on aligned.
C Ordinary max probability routing is identical. The teacher supplies a high-confidence subset. Dropping tails makes raw cross entropy infinite.
U Confidence calibration and latency in learned models.
