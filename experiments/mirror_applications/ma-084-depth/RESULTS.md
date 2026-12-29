# MA-084
H Conjugating Q recovers aligned teachers within .001 of independent depth and beats simpler shared controls at <=80% independent bytes.
T [84011, 84012, 84013]. Q aligned excess NLL 0.00756 vs best shared 0.006681. Model 1728 vs untied 2432 B. Independent excess 0.014557. 200 full batch Adam updates. Mean eval 2.581 vs untied 2.229 ms per 128 sequences. Removing step four adds 0.05921 NLL.
D FAIL on aligned teachers. Independent tied excess 0.029386, LoRA 0.008022.
C Teacher and student share the rotation family. Conjugates of one matrix cannot represent arbitrary independent layers.
U Off-family teachers, near convergence, language modeling and optimized execution remain open.
