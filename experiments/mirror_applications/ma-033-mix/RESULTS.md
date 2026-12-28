# MA-033
H A single learned template plus a task rotation can compete with independent and generated KV prefixes.
T Seeds 33011–13, 400 Adam steps. Aligned MSE Mirror 6.42e-6, bank .000187, hyper .001982, free 9.84e-7. Payload 672, 4224, 1728 and 704 B respectively. Mean eval 1.96 vs bank 1.85 ms. Private Mirror .10855 vs bank .000794. Concurrent prompt smoke during some timings.
D NOT ESTABLISHED. Mirror versus free misses the allowed error ratio by a wide margin despite costing only 32 B more.
C Learning template and angle jointly may be harder to optimize than unconstrained coefficients. No near-convergence comparison.
U Real prefixes, varied learning rates and longer training.
