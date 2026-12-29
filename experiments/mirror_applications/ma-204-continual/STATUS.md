# MA-204
H conflict reduces aligned forgetting by .05 vs joint with final NMSE within .005 of extra replay at equal model bytes.
T [204011, 204012, 204013]. conflict NMSE 0.090111 vs extra replay 0.0015677, forgetting gain 0.1777 vs joint. Conflicts 178.0/240. 4480 B plus 49152 B training examples. Private 0.6271. Aligned (final NMSE, forgetting, train seconds) {'carry': (0.3551, 0.4732, 0.1392), 'conflict': (0.09011, 0.12, 0.6379), 'extra': (0.001568, 0.00133, 0.5601), 'full': (0.0001772, 0.0, 0.1451), 'fullReplay': (0.2017, 0.1678, 0.1931), 'generated': (0.3306, 0.0, 0.1733), 'joint': (0.2235, 0.2977, 0.3208), 'lock': (0.0003208, 0.0, 0.3081), 'lora': (0.202, 0.0, 0.1924), 'orthogonal': (0.1026, 0.1363, 0.6338), 'replay': (0.002828, 0.002281, 0.4459), 'reset': (0.3586, 0.4779, 0.1519)}.
D FAIL
C First-order constraints on old minibatches do not guarantee finite-step retention. Replay directly minimizes old losses.
U Unknown task IDs, non-synthetic transfer and convergence.
