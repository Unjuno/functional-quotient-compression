# MA-317
H Direct coordinate regression stays within .03 aligned NMSE of both hard and soft ID routing at <=50% hard model bytes.
T [317011, 317012, 317013]. NMSE direct 0.32974, hard 0.06699, soft 0.05190, oracle 0.00787. 416 vs hard 2432 B. Means (aligned NMSE, routing component, ID accuracy, stress NMSE, ms per 2048 queries) {'hard': (0.066994, 0.0592, 0.938151, 0.125865, 0.417916), 'mean': (0.942564, 0.935077, 0.03125, 0.982863, 1.308196), 'mirror': (0.329742, 0.322879, 0.474609, 0.791842, 0.123844), 'oracle': (0.007868, 0.0, 1.0, 0.006119, 0.149261), 'soft': (0.051897, 0.044024, 0.938151, 0.093847, 1.645396)}.
D FAIL on CPU.
C Continuous regression shrinks predictions toward the origin. Discrete centroid classification exploits separation.
U Nonlinear regression and real task distributions.
