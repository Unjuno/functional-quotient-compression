# MA-363
H Learned sigmoid amplitude on selected tokens improves aligned residual NMSE by .01 vs hard and constant gain, within .02 of dense sigmoid, at half activation with <=.02 route flips.
T [363011, 363012, 363013]. NMSE sigmoid 0.00580, hard 0.48938, constant 0.12361, clip 0.00783. Flip 0.00342, active 0.5. Means (aligned NMSE, stress NMSE, route flips, bytes, MACs/token, ms per 4096) {'clip': (0.007834, 0.026247, 0.003418, 4296, 528.0, 0.5471393), 'constant': (0.1236089, 0.0273362, 0.003418, 4292, 528.0, 0.428937), 'dense': (0.0198422, 0.0318318, 0, 4296, 1040, 0.1633443), 'hard': (0.4893818, 0.0275214, 0.003418, 4288, 528.0, 0.476435), 'mirror': (0.005803, 0.0252914, 0.003418, 4296, 528.0, 0.6788993)}.
D PROMISING on CPU.
C Sigmoid is the aligned teacher rule. Ordinary gated residuals implement this View.
U Unsupervised routing and causal deployment.
