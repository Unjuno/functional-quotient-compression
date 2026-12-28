# MA-028
H Two successive rank transforms improve on a single fused index.
T 28011–13. MSE single .04585, reversed .11622, dense .00002450 and fused and sequential both 9.66e-15. Adapter bytes 1160 fused vs 1168 sequential. Mean eval .429 vs .370 ms. Private sequential .12897 vs independent .000768.
D FAIL. Ordered views recover the aligned task but a single ordinary address does as well.
C 64 products collapse to 16 distinct matrices. Reversing an assigned pair can hurt, while retraining the reversed dictionary would preserve the set.
U Continuous compositions, larger dictionaries and private correction.
