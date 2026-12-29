# MA-095
H Rotated GLU_gate recovers aligned teacher within .001 excess of untied at <=65% bytes and beats shared controls.
T [95011, 95012, 95013]. GLU_gate aligned excess NLL 1.626e-07 vs best non-pair shared 0.002141. Model 1792 vs untied 3200 B. Independent excess 0.010226. 200 full batch Adam updates. Untied aligned excess 2.9047e-06. Mean eval 0.455 vs untied 0.098 ms per 512 inputs across four roles. Hidden variance 0.017625, output variance 0.018476.
D PROMISING on aligned teachers. Independent tied excess 0.019342, LoRA 0.010044.
C Teacher and student share the rotation family. The independent negative lacks this shared geometry. General pair matrices contain rotations. Pair excess 3.2131e-06 aligned and 0.0069732 independent at 2176 B.
U Off-family teachers, near convergence, language modeling and optimized execution remain open.
