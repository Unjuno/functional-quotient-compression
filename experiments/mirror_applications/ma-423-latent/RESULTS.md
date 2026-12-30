# MA-423
H From eight noisy observations, learned linear code encoder beats nearest task and direct ridge by 5% MSE and uses fewer bytes than direct.
T [423011, 423012, 423013]. 8 observations MSE 0.028218 vs direct 0.028246, solve 0.072032, oracle 0.002365. 1024 vs direct 1664 B. Gate wins 0/3. Means (MSE at 2/8/16 observations, primary bytes, microseconds per 128 queries, products) {'direct': (0.52741553, 0.02824623, 0.00771601, 1664, 8.91700002, 49152), 'mirror': (0.52741512, 0.0282175, 0.00763072, 1024, 14.12866671, 28672), 'nearest': (0.96648447, 0.26763784, 0.16926949, 57472, 1414.1036667, 262144), 'oracle': (0.00236534, 0.00236534, 0.00236534, 896, 13.17700003, 49152), 'solve': (0.56517844, 0.07203208, 0.01082506, 1024, 36.88133336, 28800)}
D NOT ESTABLISHED on CPU. Excess MSE over oracle 0.025852.
C Reduced rank regression explains the behavior without special routing.
U Nonlinear task ambiguity and learned task selection.
