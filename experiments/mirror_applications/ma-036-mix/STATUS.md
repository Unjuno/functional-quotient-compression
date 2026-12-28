# MA-036
H A shared vector of log gains and one coefficient per task outperform independent magnitude tuning under correlated changes.
T 36011–13 aligned MSE 1.596e-6 vs hyper 2.930e-6 and independent 1.008e-5. Adapter 288 vs 448 and 1152 B. Total 4384 vs independent 5248 B. Mean eval .299 vs .499 ms independent. Private .01298 vs independent .00000993.
D PROMISING for aligned magnitude. No reliable latency claim.
C Ordinary rank-one factorization of log gains is identical. The synthetic teacher is exactly rank one.
U Higher rank, joint direction changes and real adapters.
