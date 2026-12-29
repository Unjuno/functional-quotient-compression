# MA-206
H Aligned mean ensemble KL within .005 of independent at fewer bytes and at least .001 better than best of single, temperature and pair gain.
T [206011, 206012, 206013]. ensemble KL 0.051268, excess 0.01368 vs independent, gain 0.000673 vs best simple. 1728 vs 6272 B. Stress KL 0.08176. Aligned (member KL, ensemble KL, JS, expected ECE, inference microseconds) {'full': (0.05122, 0.03759, 0.0138, 0.007908, 2554.1), 'gain': (0.05296, 0.05296, 9.817e-08, 0.004808, 2523.9), 'heads': (0.05493, 0.05477, 0.0001579, 0.005834, 2378.4), 'mirror': (0.05127, 0.05127, 1.355e-08, 0.004277, 3055.0), 'rank': (0.05245, 0.0524, 5.174e-05, 0.004572, 2575.5), 'single': (0.05194, 0.05194, 0.0, 0.003774, 694.3), 'temp': (0.05244, 0.05244, 1.134e-06, 0.004868, 2476.7)}.
D NOT ESTABLISHED
C Shared supervision can collapse views. Pair rotations favor aligned teachers by construction. Mean distillation need not preserve individual roles.
U Real labels, LM drafting and convergence.
