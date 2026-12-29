# MA-091
H Rotated W_up recovers aligned teacher within .001 excess of untied at <=65% bytes and beats shared controls.
T [91011, 91012, 91013]. W_up aligned excess NLL 0.0009206 vs best non-pair shared 0.02101. Model 1280 vs untied 2688 B. Independent excess 0.073895. 200 full batch Adam updates. Untied aligned excess 0.001541. Mean eval 0.415 vs untied 0.095 ms per 512 inputs across four roles. Hidden variance 0.11769, output variance 0.11505.
D PROMISING on aligned teachers. Independent tied excess 0.11957, LoRA 0.065582.
C Teacher and student share the rotation family. The independent negative lacks this shared geometry. General pair matrices contain rotations. Pair excess 0.00089706 aligned and 0.043559 independent at 1664 B.
U Off-family teachers, near convergence, language modeling and optimized execution remain open.
