# MA-209
H Aligned mean ensemble KL within .005 of independent at fewer bytes and at least .001 better than best of single, temperature and pair gain.
T [209011, 209012, 209013]. ensemble KL 0.040996, excess 0.009214 vs independent, gain 0.002498 vs best simple. 1728 vs 6272 B. Stress KL 0.07992. Aligned (member KL, ensemble KL, JS, expected ECE, inference microseconds) {'full': (0.05564, 0.03178, 0.1158, 0.006623, 2552.8), 'gain': (0.1337, 0.05163, 0.03528, 0.004421, 2939.0), 'heads': (0.05694, 0.04172, 0.1052, 0.003627, 3144.1), 'mirror': (0.05573, 0.041, 0.1037, 0.005291, 3301.6), 'rank': (0.09765, 0.04342, 0.06243, 0.00635, 2831.3), 'single': (0.1622, 0.04371, 0.0, 0.006494, 809.4), 'temp': (0.1602, 0.04349, 0.001876, 0.00637, 3099.6)}.
D NOT ESTABLISHED
C Shared supervision can collapse views. Pair rotations favor aligned teachers by construction. Mean distillation need not preserve individual roles.
U Real labels, LM drafting and convergence.
