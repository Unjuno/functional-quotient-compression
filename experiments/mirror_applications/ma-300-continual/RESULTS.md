# MA-300
H Cyclic centroid codebook retains >=99% old predictions and routing accuracy within .01 of dense at <=31% router bytes and smaller router than int8.
T [300011, 300012, 300013]. Routing accuracy 0.99910, retention 0.99957. Router 656 vs dense 2176 vs int8 704 B. Experts 4224 B. Means (aligned accuracy, retention, stress accuracy, retention, ms per 4096) {'dense': (0.999023, 1.0, 0.997559, 0.999349, 1.249523), 'group': (0.228109, 0.359701, 0.200928, 0.292101, 1.217908), 'int8': (0.999023, 1.0, 0.997559, 0.999349, 1.079032), 'mirror': (0.999105, 0.999566, 0.60376, 0.65625, 1.282417), 'rank': (0.856852, 0.859592, 0.802327, 0.828559, 1.110828)}.
D PROMISING on CPU.
C The cyclic prior matches the teacher. A post-hoc packed int4 router uses only 448 B with 99.89% aligned accuracy.
U Learned discovery and routing on natural tasks.
