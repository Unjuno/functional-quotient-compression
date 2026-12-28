# MA-018
H Allocate rank by calibration energy to beat uniform and ordinary SVD at the same bytes.
T 18011–13. Aligned MSE adaptive and ordinary SVD below 2e-15 vs uniform two .003004 and permuted .012114, all 18793 B. Uniform four also near exact at 21097 B. Private adaptive .059143 vs uniform two .059162 and uniform four .051224. Adaptive aligned eval .027 s per 4608.
D FAIL for specific gain. Adaptive ranks help against uniform allocation under exact heterogeneous rank, ordinary SVD matches.
C The synthetic budget covers every nonzero singular component. Weighting cannot improve exact representation. Unlike MA-017, serialization preserves the rank savings here.
U Underbudget noisy roles, learned bases and generalization at equal training budget.
