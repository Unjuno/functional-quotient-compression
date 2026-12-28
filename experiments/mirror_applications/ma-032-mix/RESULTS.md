# MA-032
H A single post-GELU rotation recovers aligned nonlinear functions from noisy examples.
T 32011–13 aligned MSE phase 1.76e-8, free 3.40e-8, hyper 8.44e-7 and independent decoder 3.43e-6. Bytes 1184, 1216, 1728 and 4736. Mean eval .614 vs .382 ms independent. Private .04159 vs .00000355 independent.
D PROMISING on matched rotations. Fourfold smaller adapter payload with higher mean evaluation time.
C Exact decoder and rotation prior reduce estimation variance. Linear LoRA lacks the teacher nonlinearity. No advantage over mathematically equivalent normalized regression is claimed.
U Unknown decoder, natural tasks, full model overhead.
