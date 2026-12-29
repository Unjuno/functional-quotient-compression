# MA-313
H Multiplicative task and layer codes reduce aligned residual NMSE >=10% vs tied and equal-byte additive codes within .02 of independent coordinates at <=40% coordinate bytes.
T [313011, 313012, 313013]. Residual NMSE product 0.00158, tied 0.16612, additive 0.15480, independent 0.00022. Codes 512 vs 1536 B. Drop layers 1..4 [0.20783, 0.25273, 0.3194, 0.26832]. Means (aligned NMSE, stress NMSE, total B, ms per 1536 inputs) {'add': (0.154802, 0.670473, 4736, 0.221821), 'full': (0.000218, 1.4e-05, 5760, 0.253241), 'mirror': (0.001576, 0.514636, 4736, 0.246643), 'rank2': (0.001022, 0.249652, 5248, 0.274529), 'tied': (0.166122, 0.71912, 4608, 0.194749)}.
D PROMISING on CPU.
C Teacher coefficients explicitly favor a rank-one task by layer decomposition.
U Pretrained transfer and near-convergence.
