# MA-229
H packed reduces aligned warm time by >=10 percent vs loop at worst NMSE <1e-10 and same model bytes.
T [229011, 229012, 229013]. packed 374.299 vs loop 547.129 us, ratio 0.6841. Worst NMSE 8.736e-14. Model 67712 B plus 4096 cache B. Small batch ratio 0.2212. Aligned (us, logical output MB/s) {'fold': (219.862, 1196.31), 'full': (223.726, 1172.41), 'fused': (166.109, 1578.27), 'loop': (547.129, 479.81), 'packed': (374.299, 700.96)}.
D PROMISING on CPU.
C Dispatch, allocation and data layout differences can explain throughput. Pre-folding expands the cache to full matrix size.
U GPU performance, larger banks and cold-cache effects.
