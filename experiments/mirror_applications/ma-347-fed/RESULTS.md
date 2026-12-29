# MA-347
H Signed superposition plus prototype cleanup yields prediction NMSE <=.05, recovery >=95%, at <=60% FP32 bytes and improves NMSE over raw retrieval and near-budget FP16 storage.
T [347011, 347012, 347013]. Prediction NMSE cleaned 0.11533, raw 2.34342, index 0.00226, int8 0.000029. Recovery 0.92448. 27776 vs index 3712 B. Means (aligned prediction NMSE, stress NMSE, aligned code NMSE, prototype recovery, bytes, us per 512 clients) {'fp16': (4.16237e-08, 4.25873e-08, 4.30508e-08, 1.0, 33920.0, 42.8413), 'fp32': (0.0, 0.0, 0.0, 1.0, 66688.0, 11.7977), 'index': (0.00225682, 1.33566, 0.00233526, 1.0, 3712.0, 18.6027), 'int8': (2.86944e-05, 2.92313e-05, 2.9957e-05, 1.0, 19584.0, 26.722), 'mirror': (0.115331, 1.68916, 0.122041, 0.924479, 27776.0, 412.501), 'raw': (2.34342, 2.36191, 2.37385, 0.924479, 25728.0, 378.969)}.
D FAIL on CPU.
C Cross-client interference remains after cleanup. Direct prototype indices exploit the same structure.
U Real clients, larger replication factors, privacy.
