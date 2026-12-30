# MA-414
H Affine pair angles from two coordinates reduce aligned off-manifold NMSE by .005 vs nearest, linear and quadratic matrix fits with interpolation and radial extrapolation NMSE below .01. Smaller than lookup.
T [414011, 414012, 414013]. Rotation NMSE interpolation 0.000019, radius .4 0.000007, radius 1.6 0.000040. Stress 1.6 1.17739. 224 vs lookup 1152 B. Means (aligned interpolation, inner, outer, stress inner, stress outer, bytes, us per 4096) {'angle2': (3.03752e-05, 0.00227862, 0.00789869, 0.526029, 1.1816, 320.0, 346.098), 'linear': (0.0203635, 0.029704, 0.200509, 0.48869, 1.50969, 320.0, 356.1), 'mirror': (1.87129e-05, 6.99303e-06, 4.04782e-05, 0.527864, 1.17739, 224.0, 334.301), 'nearest': (0.0143388, 0.142039, 0.147407, 0.637458, 1.24235, 1152.0, 390.438), 'quad': (0.000775943, 0.14551, 0.482446, 0.482924, 2.23575, 512.0, 389.523)}.
D PROMISING on CPU.
C Both worlds are observationally identical on the training circle. Radial dependence is unidentifiable.
U Unknown attribute manifolds and real tasks.
