# MA-217
H Masked rotation JS OOD AUROC exceeds both own entropy and plain mask JS by .01 and is within .02 of independent JS at fewer bytes.
T [217011, 217012, 217013]. ood 0.64311, gain 0.001543, gap to independent -0.04436. 1728 vs 6272 B. Stress 0.5383. Norm AUROC 0.8802. Aligned (noisy KL, clean KL, JS AUROC, entropy AUROC, inference microseconds) {'full': (1.176, 0.5273, 0.5988, 0.4104, 2895.6), 'gain': (2.611, 1.3, 0.4976, 0.3693, 3722.0), 'heads': (1.634, 0.7525, 0.5524, 0.3813, 3264.9), 'masked': (0.6133, 0.352, 0.6416, 0.3594, 4011.0), 'maskedgain': (0.6225, 0.361, 0.6376, 0.3593, 3587.1), 'maskedmirror': (0.6181, 0.3555, 0.6431, 0.3583, 3559.6), 'mirror': (2.271, 1.089, 0.5331, 0.3651, 4475.8), 'pooled': (2.13, 0.9781, 0.5, 0.3708, 907.5), 'rank': (2.269, 1.118, 0.5251, 0.3749, 3166.9), 'single': (1.495, 0.6498, 0.5, 0.3582, 814.5), 'temp': (2.727, 1.366, 0.3954, 0.3673, 3034.7)}.
D NOT ESTABLISHED
C Three members still see the damaged block. Input energy alone signals this synthetic shift.
U Real labels, LM drafting and convergence.
