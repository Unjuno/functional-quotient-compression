# MA-227
H Aligned NMSE <1e-6 at <=.65 full bytes, gain .01 over equal-byte offset.
T [227011, 227012, 227013]. Aligned NMSE 4.78e-13, 272 vs full 448 B. State 16384 vs full 16384 B. Private 1.044. Aligned (NMSE, ms, effective state MB/s) {'fold': (4.775e-13, 3.068, 686.97), 'full': (0.0, 3.546, 593.42), 'gain': (0.93, 3.286, 638.46), 'mirror': (4.775e-13, 4.915, 523.91), 'tied': (1.12, 2.562, 204.71)}.
D PROMISING for planted structure.
C A scalar spectrum rescaling exactly matches the planted teacher and is a conventional parameterization. No state saving.
U Learned dynamics, fused kernels and end-to-end tasks.
