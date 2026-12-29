# MA-195
H Closest midpoint saves 64 B vs four fresh, aligned excess <=.001 and beats keeping older by .0001.
T [195011, 195012, 195013]. merge final NMSE 0.00080071 at 4416 B. Excess 0.0004514 vs fresh, forgetting 0.0006018. Keep older 0.001237. Private NMSE 1.307. Aligned (final NMSE, forgetting, train seconds) {'carry': (0.4225, 0.5627, 0.1436), 'full': (0.0001868, 0.0, 0.1462), 'fullReplay': (0.1915, 0.1623, 0.2058), 'generated': (0.3432, 0.0, 0.1992), 'joint': (0.2561, 0.3411, 0.3879), 'lock': (0.0003493, 0.0, 0.3301), 'lora': (0.2149, 0.0, 0.228), 'merge': (0.0008007, 0.0006018, 0.3171), 'older': (0.001237, 0.001184, 0.3152), 'prune': (0.001234, 0.00118, 0.2891), 'replay': (0.001582, 0.001233, 0.5593), 'reset': (0.4476, 0.5964, 0.1606), 'reuse': (0.4502, 0.5997, 0.3447), 'split': (0.001237, 0.0, 0.2448)}.
D PROMISING
C Similarity is planted. All use counts tie, so pruning always evicts task one which has a near duplicate here.
U Unknown task IDs, non-synthetic transfer and convergence.
