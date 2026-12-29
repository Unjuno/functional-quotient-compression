# MA-234
H INT8 cuts model bytes >=5 percent vs fused at aligned time ratio <=1.1 and worst NMSE <=1e-5.
T [234011, 234012, 234013]. int8 vs fused time ratio 1.167, uniform 1.256. Worst NMSE 5.509e-06. Model 67716 B plus mean 0.0 cache B. Hits 0.00%. Aligned (us, logical output MB/s) {'eager': (3530.765, 151.73), 'full': (1024.596, 529.95), 'fused': (1703.398, 323.31), 'hot': (1259.913, 419.95), 'int8': (1987.811, 270.6), 'lazy': (1821.084, 298.51), 'lru': (2496.376, 225.23)}.
D NOT ESTABLISHED on CPU.
C Setup amortization and Python dispatch depend on trace length and skew. The hot set is supplied.
U GPU performance, larger banks and cold-cache effects.
