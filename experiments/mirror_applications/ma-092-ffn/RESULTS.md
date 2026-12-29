# MA-092
H Rotated W_down recovers aligned teacher within .001 excess of untied at <=65% bytes and beats shared controls.
T [92011, 92012, 92013]. W_down aligned excess NLL 1.36e-05 vs best non-pair shared 0.01439. Model 1216 vs untied 2688 B. Independent excess 0.096445. 200 full batch Adam updates. Untied aligned excess 3.0335e-05. Mean eval 0.214 vs untied 0.082 ms per 512 inputs across four roles. Hidden variance 0, output variance 0.15928.
D PROMISING on aligned teachers. Independent tied excess 0.12437, LoRA 0.062482.
C Teacher and student share the rotation family. The independent negative lacks this shared geometry. General pair matrices contain rotations. Pair excess 7.6388e-05 aligned and 0.06757 independent at 1408 B.
U Off-family teachers, near convergence, language modeling and optimized execution remain open.
