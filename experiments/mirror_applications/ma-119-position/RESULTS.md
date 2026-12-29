# MA-119
H Local/global mixture improves excess attention NLL by .001 over simple piecewise scaling at equal bytes.
T [119011, 119012, 119013]. Long attention excess 0 vs piecewise 0, position module 144 vs full 256 B. Mean eval 3.448 vs piecewise 3.540 ms for 64 sequences of length 512.
D FAIL on aligned. Short excess 0. Independent long 0.4156 vs piecewise 0.4156.
C Convex interpolation exactly equals scaling only the tail. Standard long excess 0.5381.
U Trained context extension and end-to-end storage.
