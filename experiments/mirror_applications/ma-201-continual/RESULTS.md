# MA-201
H momentum improves aligned step-eight acquisition NMSE by >=10 percent vs diag with final NMSE excess <=.001 and equal inference bytes.
T [201011, 201012, 201013]. momentum step 8 NMSE 0.0087853 vs diag 0.0040841, Adam 0.15371. Final 9.081e-06 vs 2.76e-14. 4480 B. Private final 1.625. Aligned (final NMSE, forgetting, train seconds) {'bank': (3.681e-05, 0.0, 0.05222), 'carry': (0.4987, 0.6644, 0.1367), 'diag': (2.76e-14, 0.0, 0.05724), 'frozen': (0.3292, 0.0, 0.0), 'full': (0.0001952, 0.0, 0.1347), 'generated': (0.3282, 0.0, 0.1551), 'initial': (2.688e-14, 0.0, 0.04088), 'lora': (0.2059, 0.0, 0.1928), 'mirror': (3.681e-05, 0.0, 0.2826), 'momentum': (9.081e-06, 0.0, 0.06431), 'pair': (0.2817, 0.0, 0.1856), 'project': (3.681e-05, 0.0, 0.05949), 'reset': (0.501, 0.6678, 0.1596), 'scalar': (1.31e-13, 0.0, 0.06217), 'stream': (1.816e-05, 0.0, 0.06173)}.
D FAIL
C Normalizing pair energy matches the planted rotation geometry. Step-size calibration and momentum lag can change the early ranking.
U Unknown task IDs, non-synthetic transfer and convergence.
