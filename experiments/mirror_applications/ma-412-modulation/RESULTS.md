# MA-412
H Four learned disjoint shear entries per role reduce NMSE by .01 vs bare signed binding and diagonal correction, within .005 of dense at <=15% dense bytes.
T [412011, 412012, 412013]. NMSE sparse 1.7755e-15, bare 0.05260, diagonal 0.05115, stress 0.07130. 4608 vs dense 69760 B. Means (aligned NMSE, stress NMSE, bytes, multiplies/example, ms per 8192) {'bare': (0.052595, 0.0741044, 4224.0, 1056.0, 0.511028), 'dense': (3.52507e-16, 2.45468e-15, 69760.0, 2080.0, 0.856837), 'diag': (0.051147, 0.0697553, 6272.0, 1088.0, 0.969102), 'mirror': (1.77551e-15, 0.0712975, 4608.0, 1060.0, 1.03001), 'rank': (0.0327244, 0.0663244, 8320.0, 1120.0, 1.31219)}.
D PROMISING on CPU.
C Exact sparse teacher structure favors recovery. Sparse indexing may exceed the cost of dense operations.
U Learned addresses and real expert distributions.
