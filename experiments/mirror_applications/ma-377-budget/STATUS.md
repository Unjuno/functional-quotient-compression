# MA-377
H Structured sinusoidal generator lowers mean aligned child NMSE by 2% vs equal-byte tanh generator and plain, within 5% of lookup, Spearman >=.9 vs independent specialist ranking.
T [377011, 377012, 377013]. NMSE sine 0.169614, tanh 0.169494, plain 0.174832, lookup 0.164693. Equal 400 B generators. Spearman 1.00000. Means (aligned NMSE, stress NMSE, Spearman, bank bytes, us per 1024 across widths) {'hyper': (0.1694943, 0.1988971, 1.0, 22032, 134.650143), 'lookup': (0.1646932, 0.1949744, 1.0, 22528, 97.8512379), 'mirror': (0.169614, 0.1990387, 1.0, 22032, 140.1778098), 'plain': (0.1748318, 0.2096705, 1.0, 21632, 66.1635715), 'private': (0.1501071, 0.1869735, 1.0, 86144, 63.0860477)}.
D FAIL on CPU.
C Both generators can represent smooth corrections and width alone may explain ranking.
U Operator variation, held-out architectures and LM tasks.
