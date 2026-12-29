# MA-254
H Mirror slim verifier reduces aligned mean closed-loop greedy latency >=5% vs both routed slim and gain, beats direct full with exact sequences and lowers MACs vs routed slim.
T [254011, 254012, 254013]. Mirror 0.3069s vs routed 0.1822s and full 0.0365s per 2048 tokens. 0 mismatches. 65792 vs 65664 B. Means (aligned s, stress s, aligned accepted per emitted token, aligned MACs) {'draft': (0.17375, 0.22678, 0.20524, 57772032), 'full': (0.03652, 0.03761, 0.0, 16777216), 'gain': (0.23116, 0.49203, 0.74561, 40557226.66667), 'mirror': (0.30685, 0.60515, 0.73324, 41662122.66667), 'routed': (0.18223, 0.44236, 0.72868, 42176853.33333)}.
D FAIL on CPU.
C Sequential Python dispatch and verifying every block with the full model penalize speculative execution.
U Parallel GPU and real LM generation. No stochastic exactness inference.
