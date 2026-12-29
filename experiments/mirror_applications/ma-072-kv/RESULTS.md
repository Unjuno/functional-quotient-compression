# MA-072
H Adaptive full-width key rotation lowers average excess NLL by 10% over best fixed baseline and adaptive clipping at matched cache budget.
T [72011, 72012, 72013]. Int4 signed Hadamard K vs Hadamard excess 0.0074437 vs 0.0076122. Cache 2442 vs 2440 B. Model 3200 B. Identity 0.016694, clipping 0.040559. Mean eval 1.136 vs Hadamard 1.135 ms per 128 queries.
IID 0.00030964 vs 0.00034954. Spike 0.014578 vs 0.014875.
D NOT ESTABLISHED. Improvement below 10%. Mean prep 6.104 vs 1.670 ms.
C Several patterns differ only by signed column permutations. Search over reconstruction error may miss attention-sensitive directions.
U Online updating, equal preparation time and real LM performance.
