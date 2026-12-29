# MA-404
H Position-conditioned scales, bias and pair mixing from rank four codes reduce aligned NMSE by .01 vs full and rank-four diagonal norm, within .005 of full pair norm at <=50% full pair bytes.
T [404011, 404012, 404013]. NMSE low-rank pair 0.000210, affine 0.05462, wrong 0.05395, stress 0.10500. 1408 vs full pair 6272 B. Means (aligned NMSE, stress NMSE, bytes, modulation multiplies/token, setup MACs, ms per 16384) {'affine': (0.0546219, 0.0529829, 4224.0, 16.0, 0.0, 1.94262), 'dense': (8.22834e-15, 8.14187e-15, 34944.0, 256.0, 0.0, 2.04596), 'low': (0.0541826, 0.115829, 1152.0, 16.0, 4096.0, 2.10654), 'mirror': (0.000209592, 0.104998, 1408.0, 32.0, 6144.0, 3.05677), 'pair': (2.64535e-16, 2.55988e-16, 6272.0, 32.0, 0.0, 2.84834), 'wrong': (0.0539503, 0.115843, 1408.0, 32.0, 6144.0, 2.675)}.
D PROMISING on CPU.
C Teacher positions share four directions with exactly the chosen pair structure. Ordinary SVD implements this view.
U Learned conditioning and real sequences.
