# MA-125
H Two shifted drafts retain top-two packet hit within .001 and improve verified throughput by 5% over on-demand top-two at smaller bytes than explicit pairs.
T [125011, 125012, 125013]. Aligned hit 39.072%, deficit 0, 1.039x online throughput, 5378 vs explicit 5504 B. Private hit 25.345% vs explicit 39.072%. Aligned tokens/s {'mirror': 4143220, 'ptp': 4189524, 'ar': 8726063, 'single': 5858431, 'mtp': 3912932, 'online': 3986514}.
D NOT ESTABLISHED on aligned.
C Batched ranking amortizes sorting over repeated contexts. Direct AR avoids the draft overhead entirely.
U Trained draft acceptance, verifier calls and LM latency.
