# MA-194
H Split saves at least 32 bytes vs fresh slots with aligned final NMSE excess <=.001 and forgetting <=.001.
T [194011, 194012, 194013]. split final NMSE 0.00037099 at 4416 B. Reuse 0.4133, fresh 0.0003697, split 0.000371 at 4416 B and 240 steps. Private NMSE 1.162. Aligned (final NMSE, forgetting, train seconds) {'carry': (0.4066, 0.5416, 0.135), 'full': (0.0001868, 0.0, 0.1351), 'fullReplay': (0.2043, 0.1744, 0.2041), 'generated': (0.4019, 0.0, 0.1696), 'joint': (0.2274, 0.3029, 0.3047), 'lock': (0.0003697, 0.0, 0.2641), 'lora': (0.2524, 0.0, 0.1902), 'replay': (0.00438, 0.003414, 0.4079), 'reset': (0.4105, 0.547, 0.1464), 'reuse': (0.4133, 0.5504, 0.2826), 'split': (0.000371, 0.0, 0.1991)}.
D PROMISING
C Frozen private slots remove overwrite by design. An exact repeated teacher makes duplicate detection easy.
U Unknown task IDs, non-synthetic transfer and convergence.
