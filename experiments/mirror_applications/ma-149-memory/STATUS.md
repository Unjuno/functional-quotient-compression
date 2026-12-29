# MA-149
H Top-two mixture beats top-one by .02 on aligned recall and matches fused query accuracy at >=1.05x its throughput.
T [149011, 149012, 149013]. Aligned recall 92.003%, gain 17.947% vs top one, deficit 0 vs fused at 32928 B, 0.377x fused throughput. Private recall 0.792%. Aligned queries/s {'mirror': 1024213, 'full': 3325094, 'top': 2579295, 'fused': 2713944, 'map': 2371565, 'walsh': 2593951}.
D FAIL on aligned.
C As in MA-148 linearity permits fusion. Average the gates before the dot product to halve dot MACs.
U Unknown routing and nonlinear interactions. Next design tests time-dependent candidate eligibility before scoring.
