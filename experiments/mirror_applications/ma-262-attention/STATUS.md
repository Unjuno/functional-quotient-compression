# MA-262
H Mirror reduces aligned mean soft target NLL by .003 nats vs both BatchEnsemble and tying, within .02 of full at <=50% bytes. Repeating best single Mirror head costs >=.005 nats.
T [262011, 262012, 262013]. Soft NLL Mirror 3.26644, gain 3.26608, tied 3.26943, full 3.23148. 0/3 wins vs all. 2240 vs 6272 B. BatchEnsemble 3.26151, collapse 3.27487. Means (aligned NLL, stress NLL, aligned collapse NLL, aligned ms per 768 tokens) {'batch': (3.26151, 3.35142, 3.27878, 1.93179), 'full': (3.23148, 3.22238, 3.29513, 1.80254), 'gain': (3.26608, 3.37163, 3.27394, 2.07206), 'mirror': (3.26644, 3.36621, 3.27487, 2.07076), 'tied': (3.26943, 3.43074, 3.26943, 1.59795)}.
D FAIL on CPU.
C Concatenation makes role identity observable. Collapsing heads may hurt even without useful attention diversity.
U Near convergence, language modeling, long cache decoding.
