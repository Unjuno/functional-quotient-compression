# MA-117
H Factored frequency deviations preserve aligned attention NLL within .001 of independent tables and beat per-head uniform and two-band scaling by .001 with fewer bytes than independent.
T [117011, 117012, 117013]. Long attention excess 3.2364e-12 vs best simple 0.47918, position module 176 vs full 256 B. Mean eval 3.707 vs full 4.186 ms for 64 sequences of length 512.
D PROMISING on aligned. Short excess 4.5342e-14. Independent long 0.53645 vs bands 0.56455.
C Teacher log deviations are exactly rank one. Ordinary SVD factorization provides the same compression.
U Trained context extension and end-to-end storage.
