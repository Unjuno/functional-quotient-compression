# MA-097
H Rotated SwiGLU_value recovers aligned teacher within .001 excess of untied at <=65% bytes and beats shared controls.
T [97011, 97012, 97013]. SwiGLU_value aligned excess NLL 0.001005 vs best non-pair shared 0.01328. Model 1792 vs untied 3200 B. Independent excess 0.080521. 200 full batch Adam updates. Untied aligned excess 0.00014434. Mean eval 0.374 vs untied 0.090 ms per 512 inputs across four roles. Hidden variance 0.11521, output variance 0.086869.
D PROMISING on aligned teachers. Independent tied excess 0.10764, LoRA 0.06187.
C Teacher and student share the rotation family. The independent negative lacks this shared geometry. General pair matrices contain rotations. Pair excess 0.00067503 aligned and 0.047572 independent at 2176 B.
U Off-family teachers, near convergence, language modeling and optimized execution remain open.
