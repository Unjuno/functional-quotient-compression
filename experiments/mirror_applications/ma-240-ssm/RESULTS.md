# MA-240
H Planar layout of rotation pairs cuts mean aligned latency >=10% vs interleaved batched at identical bytes and NMSE <1e-10 against expanded heads.
T [240011, 240012, 240013]. planar 2468.702 vs interleaved 2565.466 us, ratio 0.9623. Worst NMSE 8.193e-14. Model 198784 B plus 4096 cache B. Small batch ratio 0.9565. Aligned (us, logical output MB/s) {'full': (2347.968, 447.69), 'interleaved': (2565.466, 410.12), 'pack': (2599.924, 404.39), 'planar': (2468.702, 425.92)}.
D NOT ESTABLISHED on CPU.
C Dispatch, allocation and data layout differences can explain throughput. Unit-stride array access also helps ordinary paired operators. Expanded heads cost 655488 B.
U GPU performance, larger banks and cold-cache effects.
