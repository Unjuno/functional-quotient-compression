# MA-216
H Masked rotation noisy KL beats best of plain masks, masked gains and single by .01 within .02 of independent at fewer bytes.
T [216011, 216012, 216013]. noisy 0.65755, gain 0.01335, gap to independent -0.6362. 1728 vs 6272 B. Stress 2.597. Norm AUROC 0.8832. Aligned (noisy KL, clean KL, JS AUROC, entropy AUROC, inference microseconds) {'full': (1.294, 0.5906, 0.6026, 0.3952, 3931.9), 'gain': (2.772, 1.338, 0.5307, 0.358, 3046.7), 'heads': (1.87, 0.8937, 0.5691, 0.3805, 4461.6), 'masked': (0.6709, 0.3884, 0.656, 0.3454, 3620.9), 'maskedgain': (0.6835, 0.3975, 0.6525, 0.3408, 3705.4), 'maskedmirror': (0.6576, 0.3779, 0.6591, 0.3417, 4207.5), 'mirror': (2.341, 1.097, 0.5394, 0.3545, 4008.9), 'pooled': (2.148, 0.9809, 0.5, 0.3547, 1068.8), 'rank': (2.409, 1.129, 0.5356, 0.3589, 3366.1), 'single': (1.574, 0.6795, 0.5, 0.3403, 814.7), 'temp': (2.85, 1.397, 0.4085, 0.3603, 3151.5)}.
D PROMISING
C Three members still see the damaged block. Input energy alone signals this synthetic shift.
U Real labels, LM drafting and convergence.
