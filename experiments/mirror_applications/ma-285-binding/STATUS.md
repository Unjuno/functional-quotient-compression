# MA-285
H Two butterfly stages followed by circulant reduce aligned mean residual NMSE by 10% vs strongest single and matched controls at equal bytes to four stages.
T [285011, 285012, 285013]. NMSE hybrid 0.00366, two 0.08421, circulant 0.04083, four 0.07613, rank one 0.09670. 3/3 wins. 2176 B. Means (aligned NMSE, stress NMSE, ms per 1024 inputs, bytes) {'base': (0.13896, 0.13818, 0.01244, 1152), 'circ': (0.04083, 0.12059, 0.03713, 1664), 'four': (0.07613, 0.10292, 0.69483, 2176), 'mirror': (0.00366, 0.10234, 0.48904, 2176), 'rank': (0.0967, 0.09369, 0.0391, 2176), 'two': (0.08421, 0.11895, 0.35884, 1664)}.
D PROMISING on CPU.
C Teacher contains both component structures. Post-hoc additive control beats sequential composition on three new worlds (DIAGNOSTIC.json).
U Natural tasks and fast circulant kernels.
