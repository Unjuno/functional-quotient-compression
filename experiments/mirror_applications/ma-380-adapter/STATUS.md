# MA-380
H Input-dependent rank-four code fusion lowers aligned NMSE by .05 vs static codes, within .02 of full fusion at <=70% bytes. Equivalent to mixing reconstructed outputs within 1e-5 relative L2.
T [380011, 380012, 380013]. NMSE code fusion 0.000607, static 0.648842, full 0.000002, stress 0.233161. 5888 vs full 8832 B. Max relative composition discrepancy 1.5566531885724544e-07. Means (aligned NMSE, stress NMSE, bytes, router bytes, ms per 2048) {'full': (1.91589e-06, 7.38982e-07, 8832.0, 512.0, 1.05332), 'fullstatic': (0.648842, 0.609688, 8352.0, 32.0, 0.280127), 'mirror': (0.000606895, 0.233161, 5888.0, 512.0, 0.766202), 'output': (0.000606895, 0.233161, 5888.0, 512.0, 0.953189), 'static': (0.648842, 0.611325, 5408.0, 32.0, 0.190041)}.
D PROMISING on CPU.
C Linear mixing commutes with projection. The teacher favors rank four and conditional fusion.
U Nonlinear adapters and learned source tasks.
