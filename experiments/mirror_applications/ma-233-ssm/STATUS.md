# MA-233
H Lazy reduces aligned time >=10 percent vs eager with NMSE <1e-10 and cache <=50 percent eager.
T [233011, 233012, 233013]. lazy vs eager time ratio 0.5567, uniform 0.986. Worst NMSE 0. Model 73856 B plus mean 699061.3 cache B. Hits 91.67%. Aligned (us, logical output MB/s) {'eager': (4097.052, 129.58), 'full': (1048.102, 504.37), 'fused': (1888.906, 279.78), 'hot': (1340.267, 396.96), 'int8': (2392.216, 221.99), 'lazy': (2281.0, 245.29), 'lru': (3270.882, 187.38)}.
D PROMISING on CPU.
C Setup amortization and Python dispatch depend on trace length and skew. The hot set is supplied.
U GPU performance, larger banks and cold-cache effects.
