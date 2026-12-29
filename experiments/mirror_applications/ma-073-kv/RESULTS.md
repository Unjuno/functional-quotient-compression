# MA-073
H One residual channel per token beats rank-five joint V factorization by .001 excess NLL at no more total bytes.
T [73011, 73012, 73013]. Mean plus residual vs joint excess 0.015294 vs 0.0075246. Cache 2432 vs 2432 B. Model 2816 B. GQA2 0.014234. Mean eval 1.227 vs joint 0.685 ms per 128 queries.
Aligned 1.1842e-15 vs 1.4803e-15. Private 0.030587 vs 0.015049.
D NOT ESTABLISHED. Joint model 3072 B buys lower independent error. Both recover aligned V.
C Ordinary low-rank residual coding is identical to this view. Identity loadings on four shared channels save 256 B.
U Intermediate sharing strengths and learned language model behavior.
