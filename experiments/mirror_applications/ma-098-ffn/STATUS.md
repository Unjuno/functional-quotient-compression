# MA-098
H Rotated groups recovers aligned teacher within .001 excess of untied at <=65% bytes and beats shared controls.
T [98011, 98012, 98013]. groups aligned excess NLL 3.777e-09 vs best tied or modulation control 0.01983. Model 1216 vs untied 2688 B. Independent angle excess 0.011343. 200 full batch Adam updates. Untied aligned excess 0.0040602. Mean eval 0.429 vs untied 0.150 ms per 512 inputs across four roles. Hidden variance 0.11249, output variance 0.12059.
D PROMISING on aligned teachers. Independent tied excess 0.04233, LoRA 0.020383.
C Teacher and student share the rotation family. Free angle excess 0.0025728 aligned and 0.0052129 independent at 1280 B. General pair matrices contain rotations. Pair excess 0.00025178 aligned and 5.36e-05 independent at 1664 B.
U Off-family teachers, near convergence, language modeling and optimized execution remain open.
