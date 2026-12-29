# MA-348
H Common code improves aligned NMSE by .02 vs both single interventions, within .01 of split and private models, <=25% private bank bytes and <=10% private update bytes.
T [348011, 348012, 348013]. NMSE joint 4.25733e-08, routing 0.15213, gain 0.08623. Stress joint 0.07491 vs split 0.00000. Bank 1184 B, refresh 24 B. Means (aligned NMSE, stress NMSE, bank bytes, shared bytes, refresh bytes, ms per 8192 examples) {'gain': (0.0862291, 0.134103, 1152.0, 896.0, 24.0, 4.20392), 'mirror': (4.25733e-08, 0.0749101, 1184.0, 928.0, 24.0, 3.42699), 'private': (0.00181888, 0.00166523, 17664.0, 768.0, 544.0, 3.17613), 'route': (0.152134, 0.147394, 1056.0, 800.0, 24.0, 4.16241), 'shared': (0.384679, 0.363602, 768.0, 768.0, 0.0, 3.75124), 'split': (2.09732e-06, 5.58043e-07, 1440.0, 928.0, 32.0, 3.40308)}.
D PROMISING on CPU.
C The teacher shares a latent exactly. Ordinary linear hypernetworks implement the same map.
U Distributed fitting, data heterogeneity and unknown experts.
