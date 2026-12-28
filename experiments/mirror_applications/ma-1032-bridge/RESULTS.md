# MA-1032
H (hypothesis) A rank-eight bridge beats zero and constant pointers while preserving labels.
T (facts) Frozen CLIP and SAM2, 32 object examples, fresh 1032011–13. Native, mean, dense, rank two and rank eight all J&F .75385 versus zero .77362. The zero advantage comes from world 1032013. Mean pointer absolute error exactly zero in all three. Rank eight accuracy 12/12 versus rank two 10/12. Connector 27,920 B versus dense 533,648 and native label ridge 8,336. Total 761,825,421 B, mean propagation pipeline 5.459 s versus native 5.630 s.
D (interpretation) FAIL. No incremental tracking benefit over a constant and no savings over native.
C (alternative hypothesis) Initial mask handling may give a common placeholder. Spatial memory alone may explain successful tracks.
U Pointer diversity under point prompts, real video and degraded spatial memory remain unresolved.
