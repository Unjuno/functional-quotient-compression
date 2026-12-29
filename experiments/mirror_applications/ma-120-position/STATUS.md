# MA-120
H Document phase isolates final document within .001 excess and .001 leaked attention at no higher bytes than hard mask.
T [120011, 120012, 120013]. Long excess 0.69314, leakage 49.915% vs zero masked at 130 B each. Reset leakage 50.079%, phase 49.985%, standard 50.058%. Random split Mirror 55.368%. Mean eval 3.985 vs mask 4.855 ms per 64 sequences.
D FAIL
C Isotropic Gaussian keys preserve their distribution under rotation. Finite phase shifts cannot exclude any token from softmax support.
U Learned document cues and sparse execution. Retain explicit masks for strict separation. MA-119 was algebraic equivalence, here support differs.
