# MA-231
H fold reduces aligned warm time by >=10 percent vs fused at worst NMSE <1e-10 and same model bytes.
T [231011, 231012, 231013]. fold 232.368 vs fused 177.890 us, ratio 1.306. Worst NMSE 0. Model 67712 B plus 524288 cache B. Small batch ratio 1.031. Aligned (us, logical output MB/s) {'fold': (232.368, 1129.2), 'full': (218.44, 1200.46), 'fused': (177.89, 1477.34), 'loop': (649.179, 405.3), 'packed': (443.212, 594.63)}.
D FAIL on CPU.
C Dispatch, allocation and data layout differences can explain throughput. Pre-folding expands the cache to full matrix size.
U GPU performance, larger banks and cold-cache effects.
