# MA-081
H Two conjugated blocks recover aligned eight-step teacher at lower NLL than simpler shared controls with <=60% untied payload.
T [81011, 81012, 81013]. Aligned excess NLL 2.262e-07 vs best shared 5.446e-08. Model 2688 vs untied 8320 B. Independent excess 0.1084. 300 full batch Adam updates. Mean eval 0.463 vs untied 0.264 ms per 512 inputs. Removing step eight adds 0.02587 NLL.
D FAIL on aligned teachers. Independent tied excess 0.048307, LoRA 0.036705.
C Reciprocal gain excess 5.446e-08 at identical bytes. Dual gain 1.214e-06 at 3200 B. Only the positive coordinate parameterization differs from reciprocal.
U Off-family teachers, near convergence, language modeling and optimized execution remain open.
