# MA-409
H Eight rotated logical kernels from two bases cut NMSE by .01 vs rank-two SVD and gain sharing at <=35% full payload, within .01 of full. Effective rank >=90% of full.
T [409011, 409012, 409013]. Output NMSE rotation 0.001510, gain 0.322024, SVD2 0.335404, stress 1.184205. Effective rank 7.215 vs full 7.218. 2048 vs full 6528 B. Means (aligned output NMSE, stress NMSE, effective rank, bytes, ms per 512) {'four': (0.0928181, 0.4104612, 3.9532529, 3584, 0.5012757), 'full': (0.0, 0.0, 7.2183487, 6528, 0.4991687), 'gain': (0.3220238, 0.7365194, 5.3007992, 2048, 0.4818943), 'mirror': (0.0015099, 1.1842046, 7.2147177, 2048, 0.5741077), 'two': (0.3354042, 0.7137862, 1.9955246, 1984, 0.4968147)}.
D PROMISING on CPU.
C Known alternating groups and paired teacher rotations favor the candidate. Rank alone cannot establish useful functions.
U Learned routers and real kernels.
