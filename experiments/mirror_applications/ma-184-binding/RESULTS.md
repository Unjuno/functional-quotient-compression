# MA-184
H HRR recovers aligned experts below .01 NMSE at <=30% of independent model bytes and beats MAP and Hadamard by .01.
T [184011, 184012, 184013]. HRR address NMSE 0.4223, gain -0.008681 vs best binding control. Compact slots 0 at same 8320 B. Full-width HRR 1.031. Aligned (NMSE, microseconds) {'compact': (0.0, 153.08), 'correlation': (0.422, 133.46), 'hadamard': (0.427, 185.72), 'map': (0.414, 170.26), 'rank1': (0.621, 86.29), 'tied': (0.738, 45.69), 'untied': (0.0, 59.71)}.
D FAIL
C Known support permits exact compact packing. Independent reads retain interference. Joint inversion depends on rank and support.
U Learned supports, noisy codes and real experts.
