# MA-269
H Mirror reduces aligned mean soft target NLL by .003 nats vs both IA3 and tying, within .02 of full at <=50% bytes. Repeating best single Mirror head costs >=.005 nats.
T [269011, 269012, 269013]. Soft NLL Mirror 3.25129, gain 3.25291, tied 3.25459, full 3.21515. 1/3 wins vs all. 1920 vs 6272 B. IA3 3.25110, collapse 3.25834. Means (aligned NLL, stress NLL, aligned collapse NLL, aligned ms per 768 tokens) {'full': (3.21515, 3.20686, 3.28231, 1.86344), 'gain': (3.25291, 3.37505, 3.25588, 1.87475), 'ia3': (3.2511, 3.36377, 3.25766, 1.87926), 'mirror': (3.25129, 3.36441, 3.25834, 1.58802), 'tied': (3.25459, 3.42096, 3.25459, 1.88588)}.
D FAIL on CPU.
C Concatenation makes role identity observable. Collapsing heads may hurt even without useful attention diversity.
U Near convergence, language modeling, long cache decoding.
