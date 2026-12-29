# MA-316
H Context angles for four coordinate pairs lower aligned residual NMSE >=10% vs direct hypernetwork and rank two generation at <=50% direct state bytes and no higher total model bytes.
T [316011, 316012, 316013]. Residual NMSE angles 0.01592, direct 0.02564, rank two 0.70018. State 16 vs direct 32 B. Means (aligned NMSE, stress NMSE, model bytes, ms per 256 contexts) {'direct': (0.025643, 0.004453, 2336, 0.064929), 'gain': (0.383005, 0.513224, 1808, 0.097235), 'mirror': (0.015925, 0.463355, 1808, 0.10886), 'rank': (0.70018, 0.759752, 9728, 0.217979), 'static': (0.562337, 0.999953, 160, 0.044101)}.
D PROMISING on CPU.
C Phase teacher favors the trigonometric decoder. The emitted state omits a 1024 B temporary per context when materializing a projected matrix.
U Streaming kernels and natural context distributions.
