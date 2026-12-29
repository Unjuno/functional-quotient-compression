# MA-213
H Mean aligned KL within .005 of independent and .001 better than best single, gain or temperature at fewer bytes than independent.
T [213011, 213012, 213013]. ensemble KL 1.1303, excess 0.5898 vs independent, gain -0.4719 vs best simple. 1728 vs 6272 B. Stress KL 5.719. Aligned (member KL, ensemble KL, JS, expected ECE, inference microseconds) {'full': (1.379, 0.5405, 0.3769, 0.1622, 2727.6), 'gain': (1.34, 1.252, 0.009062, 0.3404, 3730.7), 'heads': (1.041, 0.7306, 0.137, 0.235, 2799.2), 'mirror': (1.141, 1.13, 0.005447, 0.3218, 3601.0), 'pooled': (0.9033, 0.9033, 0.0, 0.2705, 773.7), 'rank': (1.191, 1.115, 0.03106, 0.3139, 2901.4), 'single': (0.6584, 0.6584, 0.0, 0.2229, 764.4), 'temp': (1.325, 1.28, 0.00294, 0.3429, 2786.9)}.
D FAIL
C Shared weights couple bootstrap fits. Differences in overfitting can alter ensemble error.
U Real labels, LM drafting and convergence.
