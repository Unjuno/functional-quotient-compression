# MA-070
H Adaptive paired rotation lowers average excess NLL by 10% over best fixed baseline and adaptive clipping at matched cache budget.
T [70011, 70012, 70013]. Int4 adaptive vs Hadamard excess 0.021551 vs 0.012844. Cache 660 vs 656 B. Model 3200 B. Identity 0.035225, clipping 0.064981. Mean eval 1.424 vs Hadamard 1.389 ms per 128 queries.
IID 0.00053649 vs 0.00077207. Spike 0.042566 vs 0.024916.
D FAIL on pooled NLL despite lower IID error.
C Hadamard spreads a dominant channel over four dimensions while pair rotations reach only two. Spike error dominates the absolute mean.
U Whether full-width adaptive bases or attention-aware selection recover the gap. Test centroid coding separately.
