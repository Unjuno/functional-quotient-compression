# MA-077
H Two conjugated blocks recover aligned eight-step teacher at lower NLL than simpler shared controls with <=60% untied payload.
T [77011, 77012, 77013]. Aligned excess NLL 2.424e-11 vs best shared 0.02721. Model 2432 vs untied 8320 B. Independent excess 0.13353. 300 full batch Adam updates. Mean eval 1.803 vs untied 0.310 ms per 512 inputs. Removing step eight adds 0.02826 NLL.
D PROMISING on aligned teachers. Independent tied excess 0.054372, LoRA 0.040882.
C Teacher and student share the rotation family. Two shared matrices cannot represent general independent layers through conjugation.
U Off-family teachers, near convergence, language modeling and optimized execution remain open.
