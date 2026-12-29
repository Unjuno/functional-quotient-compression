# MA-239
H Shape autotuning lowers geometric mean warm latency across sizes >=10% vs development best fixed compact schedule at equal bytes, max NMSE <1e-10 vs expanded.
T [239011, 239012, 239013]. tuned 2744.475 vs batched 2609.071 us, geometric ratio 0.9549. Worst NMSE 7.169e-14. Model 198784 B plus 4096 cache B. Small batch ratio 0.8665. {'choices': ['batched', 'pack'], 'static': 'batched', 'dev_s': 1.1254518730002019} Aligned (us, logical output MB/s) {'batched': (2609.071, 405.55), 'full': (2425.287, 436.51), 'pack': (2789.029, 376.91), 'share': (2997.694, 350.06), 'tuned': (2744.475, 385.34)}.
D NOT ESTABLISHED on CPU.
C Dispatch, allocation and data layout differences can explain throughput. Two nearly equivalent BLAS calls may swap ranks across runs. Expanded heads cost 655488 B.
U GPU performance, larger banks and cold-cache effects.
