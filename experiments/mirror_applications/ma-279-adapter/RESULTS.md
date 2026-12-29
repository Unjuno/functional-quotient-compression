# MA-279
H Rotated fast factors achieve aligned diagonal NMSE <=.05 and within .01 of direct split at <=90% split and <=50% independent bytes.
T [279011, 279012, 279013]. Held-out NMSE Mirror 0.08716, gain 0.10860, split 0.00290, independent fallback 0.11641. 448 vs split 512 B. Means (aligned held-out NMSE, seen NMSE, stress held-out NMSE, ms per 2048 inputs) {'gain': (0.1086, 0.11107, 0.44488, 0.11455), 'independent': (0.11641, 0.00021, 0.36613, 0.09331), 'mirror': (0.08716, 0.07372, 0.45798, 0.11569), 'shared': (0.24875, 0.23919, 0.32726, 0.08236), 'split': (0.0029, 0.00182, 0.63924, 0.08236)}.
D FAIL on CPU.
C Axis separability favors direct split. Rotations preserve pair norms and cannot fit arbitrary changes of magnitude.
U Real adapter banks and larger compositional grids.
