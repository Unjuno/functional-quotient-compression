# MA-358
H Two Hopfield updates reduce aligned prediction NMSE by .01 vs best of hard, one step and noise-calibrated soft routing at equal payload.
T [358011, 358012, 358013]. NMSE two steps 0.14085, one 0.13372, posterior 0.12942. Entropy 0.2064 vs one 0.4152 nats. Means (aligned NMSE, stress NMSE, entropy, top1, bytes, MACs, ms per 4096) {'mirror': (0.140851, 1.116629, 0.206395, 0.912679, 3328, 1824, 0.854872), 'nearest': (0.182406, 1.245688, 0.0, 0.912191, 3328, 800, 1.060498), 'one': (0.133721, 0.980413, 0.415217, 0.912191, 3328, 800, 0.465477), 'posterior': (0.129421, 0.761315, 0.259173, 0.912191, 3328, 800, 0.542822), 'three': (0.158589, 1.190292, 0.114739, 0.912191, 3328, 2848, 1.019967), 'uniform': (0.957686, 0.957686, 3.465736, 0.030355, 1280, 288, 0.16083)}.
D FAIL on CPU.
C The calibrated one-step conditional mean is optimal in expectation under squared loss and the supplied noise model.
U Unknown noise and learned keys.
