# MA-230
H fused reduces aligned warm time by >=10 percent vs packed at worst NMSE <1e-10 and same model bytes.
T [230011, 230012, 230013]. fused 174.314 vs packed 461.326 us, ratio 0.3779. Worst NMSE 8.551e-14. Model 67712 B plus 4096 cache B. Small batch ratio 0.5654. Aligned (us, logical output MB/s) {'fold': (241.822, 1086.19), 'full': (238.34, 1101.15), 'fused': (174.314, 1505.03), 'loop': (637.11, 416.63), 'packed': (461.326, 570.5)}.
D PROMISING on CPU.
C Dispatch, allocation and data layout differences can explain throughput. Pre-folding expands the cache to full matrix size.
U GPU performance, larger banks and cold-cache effects.
