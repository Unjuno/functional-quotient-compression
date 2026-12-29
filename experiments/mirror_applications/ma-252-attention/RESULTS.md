# MA-252
H Mirror reduces aligned mean soft target NLL by .005 nats vs both gain and tying, within .02 of full, with mean raw score antisymmetric norm ratio >.1 and <=50% full bytes.
T [252011, 252012, 252013]. Soft NLL Mirror 2.27246, gain 2.27652, tied 2.28740, full 2.25288. 2/3 wins vs both. 752 vs 1856 B. Cache 49152 vs 98304 B. Means (aligned NLL, stress NLL, aligned raw asymmetry, aligned ms per 1024 tokens) {'full': (2.25288, 2.28417, 1.15155, 0.33637), 'gain': (2.27652, 2.32797, 0.0, 0.3324), 'kv': (2.25324, 2.28682, 1.1444, 0.32092), 'mirror': (2.27246, 2.33604, 1.01151, 0.65619), 'qk': (2.27358, 2.33675, 0.0, 0.2988), 'tied': (2.2874, 2.37955, 0.0, 0.37273)}.
D NOT ESTABLISHED on CPU.
C Orthogonal teacher construction favors rotations. Directionality alone may not recover independent V.
U Near convergence, language modeling, long cache decoding.
