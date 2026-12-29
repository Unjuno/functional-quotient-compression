# MA-275
H Mirror reduces aligned mean soft target NLL by .003 nats vs both BatchEnsemble and tying, within .02 of full at <=50% bytes. Repeating best single Mirror head costs >=.005 nats.
T [275011, 275012, 275013]. Soft NLL Mirror 3.23535, pair 3.23992, tied 3.24218, full 3.19903. 0/3 wins vs all. 2240 vs 6272 B. GQA 3.21973, BatchEnsemble 3.23182, collapse 3.24978. Means (aligned NLL, stress NLL, aligned collapse NLL, aligned ms per 768 tokens) {'batch': (3.23182, 3.33123, 3.25225, 1.72569), 'full': (3.19903, 3.21097, 3.2702, 1.96175), 'gqa': (3.21973, 3.338, 3.26019, 1.72807), 'mirror': (3.23535, 3.35306, 3.24978, 2.34479), 'pair': (3.23992, 3.38804, 3.24437, 1.80325), 'tied': (3.24218, 3.41863, 3.24218, 1.87715)}.
D FAIL on CPU.
C Concatenation makes role identity observable. Collapsing heads may hurt even without useful attention diversity.
U Near convergence, language modeling, long cache decoding.
