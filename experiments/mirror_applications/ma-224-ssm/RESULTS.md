# MA-224
H Aligned NMSE <1e-6 at <=30% full bytes and .01 better than best global rotation and per-output sign.
T [224011, 224012, 224013]. Aligned NMSE 0, gain 0.8279, 4800 vs 18560 B. Private NMSE 1.313. Cache adds 18432 B. Aligned (NMSE, ms, logical output MB/s) {'c4': (0.9466, 6.439, 600.75), 'cache': (0.0, 4.617, 960.15), 'full': (0.0, 5.218, 712.82), 'global': (0.8279, 2.678, 1394.92), 'mirror': (0.0, 2.633, 1407.91), 'sign': (0.9672, 6.004, 830.94), 'tied': (0.9942, 0.785, 4750.96)}.
D PROMISING for planted structure.
C Ordinary indexed C4 transforms reproduce planted rotations. Same dense compute as full.
U Learned kernels and fused execution.
