# MA-034
H One rotation per task on a learned input prompt recovers shared attention behavior at lower storage.
T 34011–13, 400 full-batch updates. Aligned MSE rotation 4.93e-7, free 5.61e-7, bank .000381, hyper .000945. Adapter bytes 416, 448, 2176 and 960. Including projection 2464 vs bank 4224 B. Mean eval 2.92 vs 3.28 ms bank. Private rotation .1041 vs bank .000242.
D PROMISING in matched synthetic attention. No speed claim under background verification load.
C Teacher uses exactly the rotation family. Two unconstrained coefficients are close. Differences from MA-033 could reflect seed or optimization rather than projection.
U Paired prefix versus prompt trials, convergence, natural task quality.
