# MA-294
H TIES on recovered angle codes reduces aligned mean task NMSE >=5% vs dense TIES, sum and mean at <=30% dense reusable bank bytes.
T [294011, 294012, 294013]. Triple NMSE angle TIES 0.15789, angle mean 0.10085, dense TIES 0.16251, dense mean 0.09255. 1344 vs dense 7296 B. Means (aligned NMSE, stress NMSE, worst member, pre-trim conflict fraction, ms per 5120 inputs) {'angle': (0.100852, 0.117638, 0.149603, 0.633333, 0.070861), 'mean': (0.09255, 0.06604, 0.135682, 0.627214, 0.053977), 'mirror': (0.157893, 0.119848, 0.294441, 0.633333, 0.113481), 'sum': (0.435203, 0.298035, 0.591872, 0.627214, 0.03925), 'ties': (0.162507, 0.126405, 0.259477, 0.627214, 0.381425)}.
D FAIL on CPU.
C Averaging directly optimizes the squared error objective over member predictions.
U Nonlinear pretrained tasks and trim sensitivity.
