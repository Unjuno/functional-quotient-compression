# MA-099
H Two-stage rotations approach dense channel blocks within .001 excess at fewer bytes and improve over pair transforms by .001.
T [99011, 99012, 99013]. blocks aligned excess NLL 0.005443 vs best tied or modulation control 0.03188. Model 1408 vs untied 2688 B. Independent projection excess 0.05593. 200 full batch Adam updates. Untied aligned excess 0.0046641. Mean eval 1.392 vs untied 0.096 ms per 512 inputs across four roles. Hidden variance 0.18159, output variance 0.18508.
D NOT ESTABLISHED on aligned teachers. Independent tied excess 0.12133, LoRA 0.065939.
C Teacher and student share the rotation family. Dense block excess 0.0011985 aligned and 0.024405 independent at 2176 B. Dense matrices contain the full rotation. Pair excess 0.018506 aligned and 0.042869 independent at 1664 B.
U Off-family teachers, near convergence, language modeling and optimized execution remain open.
