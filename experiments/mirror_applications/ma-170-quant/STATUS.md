# MA-170
H XOR context saves 5 percent vs best exact ordinary encoding on aligned weights.
T [170011, 170012, 170013]. Aligned exact XOR 3370.3 B vs delta 3363.7 B, saving -0.198% vs best conventional. Raw and joint 8320 and 3958.3 B. Private XOR 8331 B. Exact output NMSE zero. Decode plus forward microseconds {'full': 316.0, 'joint': 511.72, 'delta': 435.51, 'mirror': 365.59}.
D FAIL on aligned.
C Modular differences also map unchanged symbols to zero and uniform replacements to uniform residuals.
U Nonuniform replacements and real layer distributions.
