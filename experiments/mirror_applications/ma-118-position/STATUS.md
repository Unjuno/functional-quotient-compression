# MA-118
H Common phase preserves aligned attention within .001 of Fourier and full at fewer bytes than Fourier.
T [118011, 118012, 118013]. Long attention excess 2.3006e-15 vs best simple 0.13885, Fourier 1.8834e-15 at 384 B, position module 272 vs full 2176 B. Mean eval 3.713 vs full 5.951 ms for 64 sequences of length 512.
D PROMISING on aligned. Short excess 2.2217e-15. Independent long 0.2673 vs fourier 0.26465.
C Teacher Fourier coefficients per head are exactly rank one. Ordinary SVD factorization provides the same compression.
U Trained context extension and end-to-end storage.
