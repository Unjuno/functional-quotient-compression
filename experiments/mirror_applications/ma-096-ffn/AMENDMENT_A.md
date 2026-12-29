# A. Initialization sensitivity after MA-096
Primary outcome remains FAIL. New aligned worlds 96101 through 96106. Repeat Mirror and pair controls with three initialization offsets (900000, 910000, 920000), all else identical. No selection or tuning. Flag seed sensitivity if a world has both <.001 and >.01 excess NLL over starts. Compare failure counts >.01 by parameterization. No inference about convergence.

H Fixed-budget error depends on initialization even within a world.
T Six aligned teachers, three starts each. Run python source/sensitivity.py. All 36 payloads replayed.
D Sensitivity criterion met in 96104 only, with Mirror ranging from 6.53e-10 to .02338. Above .01 in 2/18 Mirror runs and 0/18 pair runs. Primary FAIL unchanged.
C Pair has 384 more bytes. The result does not isolate optimization from parameterization.
U Longer training and larger samples.
