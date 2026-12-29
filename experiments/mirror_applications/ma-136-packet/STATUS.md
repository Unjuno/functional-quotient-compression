# MA-136
H Adaptive exact deterministic prefix expansion reduces bytes and beats direct parallel sampling by 5% at exact quality.
T [136011, 136012, 136013]. Aligned TV 0, 1.6499x direct throughput, 9520 vs 16512 B. Fixed 2 and 4 TV 0.1865, 0.4822. Private adaptive bytes 16576. Aligned tokens/s {'mirror': 9731266, 'ptp': 5898234, 'ar': 5627558, 'fixed2': 5991016, 'mtp': 5888833, 'fixed4': 13633433}.
D PROMISING on aligned.
C Standard deterministic prefix coding yields the same savings. Width metadata costs 64 B with no deterministic prefixes.
U Learned near-determinism and variable LM calls.
