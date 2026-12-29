# MA-207
H Aligned mean member KL within .005 of independent at fewer bytes and at least .001 better than best of single, temperature and pair gain.
T [207011, 207012, 207013]. member KL 0.062008, excess 0.007604 vs independent, gain 0.08114 vs best simple. 1728 vs 6272 B. Stress KL 0.2814. Aligned (member KL, ensemble KL, JS, expected ECE, inference microseconds) {'full': (0.0544, 0.03066, 0.1306, 0.009152, 2806.5), 'gain': (0.1431, 0.05502, 0.04468, 0.008216, 2953.5), 'heads': (0.05437, 0.03863, 0.1173, 0.003113, 2743.5), 'mirror': (0.06201, 0.04529, 0.1169, 0.004247, 3132.9), 'rank': (0.09479, 0.04745, 0.08692, 0.00445, 2745.2), 'single': (0.1804, 0.04943, 0.0, 0.007437, 709.6), 'temp': (0.1796, 0.0523, 0.003938, 0.009013, 2675.6)}.
D NOT ESTABLISHED
C Shared supervision can collapse views. Pair rotations favor aligned teachers by construction. Mean distillation need not preserve individual roles.
U Real labels, LM drafting and convergence.
