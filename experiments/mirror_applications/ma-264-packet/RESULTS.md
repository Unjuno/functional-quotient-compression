# MA-264
H Mirror lowers aligned joint NLL .01 vs all shared controls with >=.05 more accepted prefix tokens than BatchEnsemble and no fewer distinct accepted bigrams at <=40% full bytes.
T [264011, 264012, 264013]. Joint NLL Mirror 9.31128, BatchEnsemble 9.30210. Prefix 2.2503 vs 2.3132. Bigrams 71.0 vs 94.0. 1408 vs full 4224 B. Means (aligned NLL, stress NLL, aligned prefix, accepted bigrams, ms per 1024 packets) {'batch': (9.3021, 10.22497, 2.31315, 94, 0.49793), 'full': (9.17097, 9.4379, 3.99056, 228.33333, 0.46648), 'gain': (9.31336, 10.36732, 2.26139, 73, 0.48916), 'mirror': (9.31128, 10.33776, 2.25033, 71, 0.50551), 'tied': (9.32394, 10.67411, 2.17513, 16, 0.35903)}.
D FAIL on CPU.
C Bigram coverage depends on the number of accepted tokens. Shared teacher weights favor repeated tokens.
U Autoregressive dependencies and end-to-end speed.
