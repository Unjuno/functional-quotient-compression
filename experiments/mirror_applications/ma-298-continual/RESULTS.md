# MA-298
H Phase superposition retains >=99% old-task top1 decisions and NMSE <=.001 at <=60% exact sparse bytes while beating sign and int8 retention.
T [298011, 298012, 298013]. Old-task top1 agreement Mirror 0.2470, sign 0.1721, int8 0.9929. 1216 vs int8 1248 vs exact 4288 B. Means (retention at 2/4/8, stress at 8, aligned NMSE and ms at 8) {'exact': ([1.0, 1.0, 1.0], 1.0, 0.0, 0.09354), 'int8': ([0.98698, 0.99132, 0.99293], 0.9933, 4.3e-05, 0.09518), 'mirror': ([0.45964, 0.33073, 0.24702], 0.22675, 3.401525, 0.35713), 'scatter': ([1.0, 1.0, 1.0], 1.0, 0.0, 0.09404), 'sign': ([0.30859, 0.23047, 0.17206], 0.15681, 7.408246, 0.10311)}.
D FAIL on CPU.
C Packing independent rows into the same slots discards disjoint support separation. Quantization preserves row identity.
U Learned discovery and task-agnostic routing.
