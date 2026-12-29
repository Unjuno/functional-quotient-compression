# MA-203
H Natural improves aligned step-eight NMSE vs native diagonal by 10 percent and final excess <=.001 at equal bytes.
T [203011, 203012, 203013]. natural step 8 NMSE 0.003814 vs diag 0.003814, Adam 0.13959. Final 2.804e-14 vs 2.804e-14. 4480 B. Private final 1.546. Aligned (final NMSE, forgetting, train seconds) {'bank': (3.263e-05, 0.0, 0.06388), 'carry': (0.4326, 0.5763, 0.1621), 'diag': (2.804e-14, 0.0, 0.07568), 'frozen': (0.3093, 0.0, 0.0), 'full': (0.0001871, 0.0, 0.1984), 'generated': (0.3087, 0.0, 0.1807), 'initial': (2.734e-14, 0.0, 0.0551), 'lora': (0.1969, 0.0, 0.229), 'mirror': (3.263e-05, 0.0, 0.2819), 'mixedDiagonal': (8.606e-14, 0.0, 0.0853), 'momentum': (8.453e-06, 0.0, 0.07675), 'natural': (2.804e-14, 0.0, 0.1047), 'pair': (0.2661, 0.0, 0.2024), 'project': (3.263e-05, 0.0, 0.0589), 'reset': (0.4402, 0.5866, 0.1576), 'scalar': (2.173e-13, 0.0, 0.06825), 'stream': (1.528e-05, 0.0, 0.06493)}.
D FAIL
C Orthogonal change of coordinates cancels in the full inverse. The native pair metric is already diagonal.
U Unknown task IDs, non-synthetic transfer and convergence.
