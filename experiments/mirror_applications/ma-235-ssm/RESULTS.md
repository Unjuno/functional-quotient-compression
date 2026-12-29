# MA-235
H group saves >=10 percent aligned time vs simd at equal model bytes and worst NMSE <1e-10.
T [235011, 235012, 235013]. group 1066.537 vs simd 355.540 us, ratio 3. Worst NMSE 8.604e-14. Model 73856 B plus 16384 cache B. Skewed ratio 2.224. Aligned (us, logical output MB/s) {'full': (1047.177, 501.29), 'group': (1066.537, 498.75), 'numpy': (966.241, 547.05), 'scalar': (417.907, 1260.08), 'simd': (355.54, 1480.91)}.
D FAIL on CPU.
C Sorting and dispatch add work. Scalar compiler vectorization disabled to isolate explicit SIMD.
U GPU performance, larger banks and cold-cache effects.
