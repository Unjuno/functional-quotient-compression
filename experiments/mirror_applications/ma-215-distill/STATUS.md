# MA-215
H Hidden rotation JS correlation exceeds both logit rotation and hidden gain by .02 and reaches .5 at fewer bytes than independent.
T [215011, 215012, 215013]. JS rank correlation vs independent proxy 0.191, output 0.1286, gain 0.1787, heads 0.3014. 1792 vs 6272 B. Stress 0.1217. Aligned (member KL, ensemble KL, JS, expected ECE, inference microseconds) {'full': (1.372, 0.548, 0.374, 0.1623, 2962.3), 'gain': (1.504, 1.461, 0.005121, 0.359, 2972.2), 'heads': (1.145, 0.8785, 0.1188, 0.2594, 2963.6), 'hidden': (1.269, 1.25, 0.007508, 0.3378, 4521.4), 'hiddenGain': (1.472, 1.41, 0.0106, 0.3555, 2969.3), 'mirror': (1.217, 1.202, 0.00687, 0.3306, 3474.5), 'pooled': (1.002, 1.002, 0.0, 0.2943, 715.2), 'rank': (1.298, 1.236, 0.02487, 0.3325, 3048.3), 'single': (0.705, 0.705, 0.0, 0.2315, 812.5), 'temp': (1.638, 1.581, 0.00279, 0.3822, 2951.2)}.
D FAIL
C Bootstrap draws are shared. Correlation with a finite ensemble does not establish posterior uncertainty.
U Real labels, LM drafting and convergence.
