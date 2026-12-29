# MA-180
H Tensor binding achieves aligned NMSE <1e-6 at <=40% untied model bytes and beats equal-width slots by 10% in warm latency.
T [180011, 180012, 180013]. Tensor NMSE 1.64e-14, 2.08x slot time with identical 8320 B model and 262144 B bundle. Private NMSE 0.7486. Aligned (NMSE, microseconds) {'correlation': (0.75, 1481.87), 'hadamard': (0.752, 588.1), 'map': (0.753, 765.44), 'rank1': (0.0, 189.94), 'slots': (0.0, 45.03), 'tensor': (1.64e-14, 93.65), 'untied': (0.0, 51.85)}.
D FAIL
C Slots are the identity basis. Orthogonal mixing costs two extra products without reducing bundle width.
U Sparse retrieval and nonorthogonal role keys.
