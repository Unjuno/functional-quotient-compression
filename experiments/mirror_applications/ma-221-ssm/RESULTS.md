# MA-221
H Aligned NMSE below 1e-6 at <=.7 times model bytes of shared recurrence private readouts, quarter independent state and .01 gain vs pair gains.
T [221011, 221012, 221013]. Aligned NMSE 1.1e-14, 3648 vs heads 6464 B. State 4096 vs full 16384 B. Private 1.556. Aligned (NMSE, ms, effective state MB/s) {'fold': (9.833e-15, 1.32, 398.6), 'full': (0.0, 1.927, 1101.58), 'gain': (0.297, 2.262, 240.35), 'heads': (0.0, 1.975, 318.22), 'mirror': (1.102e-14, 4.922, 107.28), 'rank': (0.295, 1.276, 413.19), 'tied': (0.4135, 1.384, 383.76)}.
D PROMISING for planted structure.
C Ordinary shared recurrence saves identical state bytes. Absorbing rotations into projections is equivalent at additional cache cost.
U Learned dynamics, fused kernels and end-to-end tasks.
