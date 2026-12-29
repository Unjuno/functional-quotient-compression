# MA-100
H Sparse rotation matches free within .001 aligned excess while reducing bytes with paid indices.
T [100011, 100012, 100013]. sparse aligned excess NLL 0.005177 vs best tied or modulation control 0.006494. Model 1216 vs untied 2688 B. Independent angle excess 0.026091. 200 full batch Adam updates. Untied aligned excess 0.0022259. Mean eval 0.554 vs untied 0.108 ms per 512 inputs across four roles. Hidden variance 0.024421, output variance 0.025157.
D NOT ESTABLISHED on aligned teachers. Independent tied excess 0.03466, LoRA 0.015761.
C Teacher and student share the rotation family. Free angle excess 0.0049481 aligned and 0.011955 independent at 1280 B. General pair matrices contain rotations. Pair excess 0.0031581 aligned and 0.0040683 independent at 1664 B.
U Off-family teachers, near convergence, language modeling and optimized execution remain open.
