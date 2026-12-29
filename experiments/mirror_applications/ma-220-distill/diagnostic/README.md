# MA-220 A1 exploratory redesign
After both two-view policies missed quality, test three-way unanimous early exit on maskedmirror only. Same aligned training, new seeds 220111 to 220113. Compare four, two-way agreement and three-way agreement. Hypothesis: mean KL excess <=.02 with >=5 percent MAC savings and lower time than four. No change to original decision. Run python diagnostic/three.py from MA-220.

T Mean (KL, dense MACs, ms) four (0.36925, 3145728, 3.783), two-way exit (0.42392, 2455808, 3.648), three-way exit (0.38469, 2937088, 4.281). All 1728 B.
D FAIL. Three-way recovers quality within the margin and saves 6.63 percent MACs but takes longer.
C Dispatch overhead may dominate tiny products.
U Fused execution and larger models.
