# MA-259
H Projected Fourier unbinding at 8 tasks halves aligned NMSE vs random phase and VeRA, within .01 of direct group mean at <=60% independent LoRA bytes.
T [259011, 259012, 259013]. 8 tasks NMSE Fourier 0.00120, mean 0.00075, random 1.13647, VeRA 0.98615. 2176 vs mean 1152 B. Means (aligned NMSE for 2/4/8/16, stress at 8, aligned ms at 8) {'fourier': ([0.0009, 0.0009, 0.0012, 2.8533], 1.3957, 0.053), 'independent': ([0.0, 0.0, 0.0, 0.0], 0.0, 0.0235), 'mean': ([0.0008, 0.0007, 0.0007, 0.0007], 0.9799, 0.0279), 'random': ([0.254, 0.2826, 1.1365, 2.8334], 1.3283, 0.051), 'vera': ([0.9642, 0.981, 0.9862, 0.9842], 0.9857, 0.0623)}.
D FAIL on CPU.
C Explicit group averaging removes redundant dimensions more cheaply. Powers alias after eight.
U Real adapter factors and nonrepeated subspaces.
