# MA-200
H diag improves aligned step-eight acquisition NMSE by >=10 percent vs scalar with final NMSE excess <=.001 and equal inference bytes.
T [200011, 200012, 200013]. diag step 8 NMSE 0.0042562 vs scalar 0.0052383, Adam 0.16051. Final 2.626e-14 vs 3.658e-13. 4480 B. Private final 1.605. Aligned (final NMSE, forgetting, train seconds) {'bank': (3.583e-05, 0.0, 0.06236), 'carry': (0.4687, 0.6244, 0.1787), 'diag': (2.626e-14, 0.0, 0.06864), 'frozen': (0.3424, 0.0, 0.0), 'full': (0.0001901, 0.0, 0.1734), 'generated': (0.3409, 0.0, 0.2121), 'initial': (2.548e-14, 0.0, 0.04914), 'lora': (0.2062, 0.0, 0.2722), 'mirror': (3.583e-05, 0.0, 0.3182), 'momentum': (9.472e-06, 0.0, 0.08543), 'pair': (0.2926, 0.0, 0.2636), 'project': (3.583e-05, 0.0, 0.07223), 'reset': (0.4689, 0.625, 0.1946), 'scalar': (3.658e-13, 0.0, 0.07868), 'stream': (1.923e-05, 0.0, 0.07337)}.
D PROMISING
C Normalizing pair energy matches the planted rotation geometry. Step-size calibration and momentum lag can change the early ranking.
U Unknown task IDs, non-synthetic transfer and convergence.
