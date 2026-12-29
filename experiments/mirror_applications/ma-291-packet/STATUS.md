# MA-291
H Circular fast plan reduces aligned joint NLL by .1 nat and improves valid path fraction by .05 vs best same-state Cartesian and static and random input controls at <=8 state bytes.
T [291011, 291012, 291013]. Joint NLL 1.8681, valid 0.8194, gains 0.8062 nats and 0.1193 vs strongest controls per metric. State 8 B per packet. Means (aligned NLL, valid, stress NLL, stress valid, aligned tokens/s) {'hist': (3.72203, 0.54346, 5.60327, 0.52987, 3941819.85256), 'mean': (2.67431, 0.70011, 6.81044, 0.17163, 14078385.01446), 'mirror': (1.86809, 0.81942, 6.15293, 0.36499, 4532389.19117), 'random': (2.77259, 0.12077, 2.77259, 0.24691, 18245940.71897), 'static': (6.54029, 0.12378, 6.54885, 0.24691, 13980619.49962)}.
D PROMISING on CPU.
C Ordinary circular statistics explain the gain. A single phase discards multimodal context.
U Learned planning and unconstrained sequences.
