# MA-040
H Residual thresholding retains earlier tasks and saves at least a quarter of the full bank payload.
T 40011–13. All mixed streams select four private updates. No prior weights change. MSE .0003818 vs linear .0003831, fixed .02983 and bank .0007538. Adapter 5272 vs 8328 B but total 9368 vs 12424 (75.40%). Mean final eval .533 vs .643 ms bank. Fully independent tasks select eight private updates and cost 1024 B more than bank at identical quality.
D NOT ESTABLISHED on full bytes. Adapter-only ratio 63.30% would pass. The protocol did not explicitly qualify the byte threshold.
C Ordinary linear fallback nearly matches. Most gain is the choice to allocate private state, and append-only retention is structural.
U Gradual distribution changes, learned templates and threshold sensitivity.
