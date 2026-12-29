# MA-109
H Inverse head rotation improves excess by .001 over ordinary tying and equivalent tied embedding implementation at no more bytes.
T [109011, 109012, 109013]. Explicit inverse vs rotated tying excess 5.597e-15 vs 1.147e-14, both 9472 B. Max logit difference 1.907e-06. Mean eval 0.186 vs rotated 0.169 ms per 512 inputs.
D FAIL. Ordinary tied excess 0.23825 random vs 6.4283e-15 identity.
C Orthogonal inverse equals transpose, so one transformed tied table implements both roles.
U Nonorthogonal and nonlinear learned variants.
