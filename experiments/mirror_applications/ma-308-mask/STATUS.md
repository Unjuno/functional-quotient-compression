# MA-308
H Cyclic subnetwork routing reduces aligned NMSE 10% vs tied and stays within .02 of independent sparse MoE and explicit masks at <=70% private bytes and smaller than packed masks.
T [308011, 308012, 308013]. NMSE cyclic 0.19422, private 0.00088, explicit 0.00088. Routing 0.99886. 3212 vs packed 3232 B. Means (aligned NMSE, oracle routing NMSE, stress NMSE, bytes, ms per 2048) {'correct': (0.000877, 0.0, 0.765723, 3238.666667, 0.911026), 'mirror': (0.194223, 0.193435, 0.940131, 3212, 0.994945), 'packed': (0.000877, 0.0, 0.765723, 3232, 0.748028), 'private': (0.000877, 0.0, 0.002163, 9376, 0.741899), 'tied': (0.745923, 0.745923, 1.03834, 3204, 0.876658)}.
D FAIL on CPU.
C Explicit masks cost only 32 bytes total. A single swapped row can disrupt predictions even with correct routing.
U Learned masks and natural task routing.
