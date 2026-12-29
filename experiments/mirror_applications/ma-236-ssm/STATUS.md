# MA-236
H simd saves >=10 percent aligned time vs scalar at equal model bytes and worst NMSE <1e-10.
T [236011, 236012, 236013]. simd 422.203 vs scalar 540.390 us, ratio 0.7813. Worst NMSE 8.844e-14. Model 73856 B plus 16384 cache B. Skewed ratio 0.8472. Aligned (us, logical output MB/s) {'full': (1449.908, 375.11), 'group': (1435.344, 377.36), 'numpy': (1374.114, 388.08), 'scalar': (540.39, 979.86), 'simd': (422.203, 1257.51)}.
D PROMISING on CPU.
C Sorting and dispatch add work. Scalar compiler vectorization disabled to isolate explicit SIMD.
U GPU performance, larger banks and cold-cache effects.
