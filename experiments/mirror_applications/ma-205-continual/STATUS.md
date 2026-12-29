# MA-205
H orthogonal reduces aligned forgetting by .05 vs joint with final NMSE within .005 of extra replay at equal model bytes.
T [205011, 205012, 205013]. orthogonal NMSE 0.098293 vs extra replay 0.003354, forgetting gain 0.2265 vs joint. Conflicts 178.0/240. 4480 B plus 49152 B training examples. Private 0.6376. Aligned (final NMSE, forgetting, train seconds) {'carry': (0.4279, 0.57, 0.1344), 'conflict': (0.08484, 0.113, 0.5451), 'extra': (0.003354, 0.003253, 0.4772), 'full': (0.0001757, 0.0, 0.135), 'fullReplay': (0.2241, 0.2055, 0.1952), 'generated': (0.3414, 0.0, 0.1607), 'joint': (0.2682, 0.3574, 0.2893), 'lock': (0.0003689, 0.0, 0.2353), 'lora': (0.2131, 0.0, 0.1855), 'orthogonal': (0.09829, 0.1309, 0.6092), 'replay': (0.005262, 0.005091, 0.3857), 'reset': (0.43, 0.5731, 0.1317)}.
D FAIL
C First-order constraints on old minibatches do not guarantee finite-step retention. Replay directly minimizes old losses.
U Unknown task IDs, non-synthetic transfer and convergence.
