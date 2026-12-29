# MA-226
H Aligned NMSE <1e-6 at <=.65 full bytes, gain .01 over equal-byte offset.
T [226011, 226012, 226013]. Aligned NMSE 1.89e-15, 272 vs full 448 B. State 16384 vs full 16384 B. Private 0.3678. Aligned (NMSE, ms, effective state MB/s) {'fold': (1.893e-15, 3.52, 600.34), 'full': (0.0, 4.065, 516.72), 'gain': (0.106, 3.71, 573.14), 'mirror': (1.893e-15, 4.317, 505.54), 'tied': (0.07634, 2.819, 186.25)}.
D PROMISING for planted structure.
C A scalar spectrum rescaling exactly matches the planted teacher and is a conventional parameterization. No state saving.
U Learned dynamics, fused kernels and end-to-end tasks.
