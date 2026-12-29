# MA-093
H Rotated hidden recovers aligned teacher within .001 excess of untied at <=65% bytes and beats shared controls.
T [93011, 93012, 93013]. hidden aligned excess NLL 2.57e-08 vs best non-pair shared 0.0154. Model 1280 vs untied 2688 B. Independent excess 0.052305. 200 full batch Adam updates. Untied aligned excess 4.7408e-05. Mean eval 0.500 vs untied 0.047 ms per 512 inputs across four roles. Hidden variance 0.15703, output variance 0.14184.
D PROMISING on aligned teachers. Independent tied excess 0.12165, LoRA 0.059296.
C Teacher and student share the rotation family. The independent negative lacks this shared geometry. General pair matrices contain rotations. Pair excess 1.4214e-05 aligned and 0.028931 independent at 1664 B.
T Folded export 2688 B, maximum logit delta 9.537e-07, mean across both conditions 0.069 ms.
U Off-family teachers, near convergence, language modeling and optimized execution remain open.
