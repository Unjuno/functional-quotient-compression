# MA-263
H Adding rotations to BatchEnsemble reduces aligned final mean NMSE >=5% vs both plain and matched bias slots while not increasing mean forgetting by >.01 vs plain at <=30% independent bytes.
T [263011, 263012, 263013]. Final NMSE Mirror 0.07293, bias 0.05811, BatchEnsemble 0.05802, independent 0.00260. 0/3 wins vs both. 2304 vs 6272 B. Means (aligned NMSE, stress NMSE, aligned forgetting, positive transfer, aligned ms per 1536) {'batch': (0.05802, 1.62206, 0.06854, 0.0, 0.15298), 'bias': (0.05811, 1.62323, 0.06858, 0.0, 0.18769), 'independent': (0.0026, 0.00263, 0.0, 0.0, 0.05324), 'mirror': (0.07293, 1.58724, 0.08632, 0.0, 0.95296), 'shared': (0.05972, 1.67244, 0.07059, 0.0, 0.05176)}.
D FAIL on CPU.
C Slot gains can absorb scale while backbone drift disrupts prior tasks. Bias is weak for centered linear targets.
U Replay, task discovery and nonlinear transfer.
