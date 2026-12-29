# MA-196
H Pruning oldest least-used slot saves 64 B vs fresh at aligned excess <=.001 and forgetting <=.001.
T [196011, 196012, 196013]. prune final NMSE 0.0012565 at 4416 B. Excess 0.0009034 vs fresh, forgetting 0.001205. Keep older 0.001255. Private NMSE 1.581. Aligned (final NMSE, forgetting, train seconds) {'carry': (0.4285, 0.571, 0.1917), 'full': (0.0001871, 0.0, 0.1931), 'fullReplay': (0.1824, 0.158, 0.2791), 'generated': (0.371, 0.0, 0.2175), 'joint': (0.2571, 0.3426, 0.3829), 'lock': (0.0003531, 0.0, 0.4512), 'lora': (0.2359, 0.0, 0.2395), 'merge': (0.0008138, 0.0006143, 0.3275), 'older': (0.001255, 0.001203, 0.3341), 'prune': (0.001256, 0.001205, 0.339), 'replay': (0.002238, 0.002079, 0.593), 'reset': (0.4303, 0.5734, 0.1717), 'reuse': (0.4315, 0.5747, 0.3731), 'split': (0.001255, 0.0, 0.2681)}.
D NOT ESTABLISHED
C Similarity is planted. All use counts tie, so pruning always evicts task one which has a near duplicate here.
U Unknown task IDs, non-synthetic transfer and convergence.
