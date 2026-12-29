# MA-225
H Aligned NMSE <1e-6 with <=30% independent model bytes and .01 improvement over pair gains.
T [225011, 225012, 225013]. Aligned NMSE 1.84e-13, 4544 vs full 16576 B. State 16384 vs full 16384 B. Private 1.303. Aligned (NMSE, ms, effective state MB/s) {'fold': (1.703e-13, 1.455, 1448.33), 'full': (0.0, 1.347, 1597.76), 'gain': (0.5462, 2.126, 1000.8), 'mirror': (1.84e-13, 3.604, 581.95), 'rank': (0.5656, 1.215, 1732.81), 'tied': (0.9636, 1.315, 401.27)}.
D PROMISING for planted structure.
C Ordinary column rotations and cached transitions are equivalent. No state savings.
U Learned dynamics, fused kernels and end-to-end tasks.
