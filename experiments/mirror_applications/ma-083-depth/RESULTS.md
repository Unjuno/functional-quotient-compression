# MA-083
H Conjugating FFN_in recovers aligned teachers within .001 of independent depth and beats simpler shared controls at <=80% independent bytes.
T [83011, 83012, 83013]. FFN_in aligned excess NLL 3.231e-09 vs best shared 0.009089. Model 1728 vs untied 2432 B. Independent excess 0.038896. 200 full batch Adam updates. Mean eval 3.676 vs untied 1.950 ms per 128 sequences. Removing step four adds 0.08005 NLL.
D PROMISING on aligned teachers. Independent tied excess 0.050689, LoRA 0.021794.
C Teacher and student share the rotation family. Conjugates of one matrix cannot represent arbitrary independent layers.
U Off-family teachers, near convergence, language modeling and optimized execution remain open.
