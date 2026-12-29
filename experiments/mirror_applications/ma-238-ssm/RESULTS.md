# MA-238
H Reuse of a common prefix across eight rotation views cuts mean aligned latency >=10% vs repeated prefix at identical bytes and NMSE <1e-10 against expanded heads.
T [238011, 238012, 238013]. share 3423.255 vs repeat 5479.446 us, ratio 0.6247. Worst NMSE 6.609e-14. Model 198784 B plus 4096 cache B. Small batch ratio 0.7606. Aligned (us, logical output MB/s) {'full': (2580.859, 426.27), 'pack': (2869.38, 367.24), 'repeat': (5479.446, 191.91), 'share': (3423.255, 313.57)}.
D PROMISING on CPU.
C Dispatch, allocation and data layout differences can explain throughput. Generic prefix caching saves the same redundant products. Expanded heads cost 655488 B.
U GPU performance, larger banks and cold-cache effects.
