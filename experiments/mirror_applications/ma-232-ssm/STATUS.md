# MA-232
H Hot reduces aligned trace time >=10 percent vs fused with NMSE <1e-10 and cache <=15 percent eager.
T [232011, 232012, 232013]. hot vs fused time ratio 0.8505, uniform 1.51. Worst NMSE 7.964e-14. Model 73856 B plus mean 262148.0 cache B. Hits 95.83%. Aligned (us, logical output MB/s) {'eager': (4322.552, 121.47), 'full': (1155.889, 456.74), 'fused': (1848.481, 294.72), 'hot': (1572.188, 336.06), 'int8': (2233.611, 238.84), 'lazy': (2006.514, 269.27), 'lru': (2866.411, 192.4)}.
D PROMISING on CPU.
C Setup amortization and Python dispatch depend on trace length and skew. The hot set is supplied.
U GPU performance, larger banks and cold-cache effects.
