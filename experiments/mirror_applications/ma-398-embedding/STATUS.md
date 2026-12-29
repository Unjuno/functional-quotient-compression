# MA-398
H Cluster validation functions after private code fitting to reduce audit NLL by .01 vs fixed hash and random groups and stay within .02 of private at <=40% bytes. Compare ordinary code clustering separately.
T [398011, 398012, 398013]. NLL functional 2.403172, code 2.403172, hash 2.737304, private 2.402641. 1408 vs private 8832 B. Means (aligned NLL, stress NLL, aligned reconstruction NMSE, bytes, fit seconds, us per 16384) {'code': (2.4031715, 2.6012087, 0.0026983, 1408, 0.0935214, 150.8953331), 'hash': (2.7373041, 2.7551318, 0.9026609, 1152, 0.1209846, 129.2389995), 'mirror': (2.4031715, 2.6053661, 0.0026983, 1408, 0.1275249, 150.3813352), 'private': (2.4026409, 2.4154905, 0.0013536, 8832, 0.0888956, 123.6669996), 'random': (2.7416632, 2.7566783, 0.9114031, 1408, 0.1189118, 118.9283345)}.
D PROMISING on CPU.
C Ordinary code clustering can recover the same groups. Teacher explicitly contains sixteen prototypes.
U Nonlinear embeddings, task transfer and learned vocabularies.
