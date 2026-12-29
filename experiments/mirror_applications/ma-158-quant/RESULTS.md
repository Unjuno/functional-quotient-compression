# MA-158
H Rotation of shared pair codebook preserves aligned independent VQ activation NMSE within .005 at fewer bytes and beats equal-byte gain by .01.
T [158011, 158012, 158013]. Aligned activation NMSE 0.105367, excess 0, NMSE reduction 0.4748 vs scalar gain. 1296 vs independent 4736 B. Private NMSE 1.417 vs full 0.10574. Aligned decode microseconds {'mirror': 243.55, 'full': 265.16, 'tied': 66.14, 'gain': 67.0, 'rank1': 131.57, 'tables': 244.13}.
D PROMISING on aligned.
C Euclidean Lloyd coding commutes with rotations under matched initialization. Ordinary Procrustes alignment is identical.
U Learned weight distributions and fused low-bit kernels.
