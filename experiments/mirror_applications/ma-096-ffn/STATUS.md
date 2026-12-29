# MA-096
H Rotated SwiGLU_gate recovers aligned teacher within .001 excess of untied at <=65% bytes and beats shared controls.
T [96011, 96012, 96013]. SwiGLU_gate aligned excess NLL 0.02599 vs best non-pair shared 0.0202. Model 1792 vs untied 3200 B. Independent excess 0.085902. 200 full batch Adam updates. Untied aligned excess 7.6983e-06. Mean eval 0.637 vs untied 0.130 ms per 512 inputs across four roles. Hidden variance 0.13388, output variance 0.13614.
D FAIL on aligned teachers. Independent tied excess 0.12089, LoRA 0.074673.
C Teacher and student share the rotation family. The independent negative lacks this shared geometry. General pair matrices contain rotations. Pair excess 2.7082e-06 aligned and 0.060776 independent at 2176 B.
U Off-family teachers, near convergence, language modeling and optimized execution remain open.
