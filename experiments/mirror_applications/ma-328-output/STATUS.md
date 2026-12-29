# MA-328
H Ranks 1,1,2,3 reduce aligned NLL by .003 vs both reverse and fixed two within .01 fixed three at <=105% fixed two bytes and lower mean contraction MACs than two.
T [328011, 328012, 328013]. Soft NLL adaptive 2.39655, reverse 2.47181, fixed two 2.41303. single head penalty 0.41582. 1632 vs two 1568 B. Means (aligned NLL, stress NLL, single-head NLL, microseconds per token, payload bytes, assembly MACs) {'full': (2.376875, 2.29974, 2.821206, 10.461999, 5248, 0), 'mirror': (2.39655, 2.691172, 2.812373, 27.799832, 1632, 508), 'one': (2.497739, 2.74083, 2.721974, 28.042167, 1296, 272), 'reverse': (2.471806, 2.690801, 2.778615, 27.40075, 1632, 508), 'three': (2.37768, 2.633097, 2.820215, 27.45825, 1968, 912), 'two': (2.413032, 2.695591, 2.788032, 27.719583, 1568, 576)}.
D NOT ESTABLISHED on CPU.
C Oracle rank order matches the teacher. Initialization and nonconvex training may obscure representational quality.
U Pretrained models and near convergence.
