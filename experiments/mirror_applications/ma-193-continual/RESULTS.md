# MA-193
H Fresh slots reduce aligned forgetting and final NMSE by .05 vs reuse at fewer bytes than LoRA and final NMSE below .01.
T [193011, 193012, 193013]. lock final NMSE 0.0003332 at 4480 B. Reuse 0.4389, fresh 0.0003332, split 0.0003351 at 4416 B and 240 steps. Private NMSE 1.197. Aligned (final NMSE, forgetting, train seconds) {'carry': (0.4359, 0.5809, 0.1506), 'full': (0.0001757, 0.0, 0.1509), 'fullReplay': (0.1858, 0.1634, 0.1922), 'generated': (0.3241, 0.0, 0.1892), 'joint': (0.26, 0.3464, 0.3401), 'lock': (0.0003332, 0.0, 0.2811), 'lora': (0.2083, 0.0, 0.2231), 'replay': (0.002088, 0.001724, 0.4619), 'reset': (0.436, 0.5811, 0.1496), 'reuse': (0.4389, 0.5847, 0.2846), 'split': (0.0003351, 0.0, 0.215)}.
D PROMISING
C Frozen private slots remove overwrite by design. An exact repeated teacher makes duplicate detection easy.
U Unknown task IDs, non-synthetic transfer and convergence.
