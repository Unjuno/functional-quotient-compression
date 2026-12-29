# MA-085
H Conjugating block recovers aligned teachers within .001 of independent depth and beats simpler shared controls at <=80% independent bytes.
T [85011, 85012, 85013]. block aligned excess NLL 0.004745 vs best shared 0.0217. Model 1728 vs untied 6272 B. Independent excess 0.21549. 200 full batch Adam updates. Untied aligned excess 0.0041419. Mean eval 3.068 vs untied 1.991 ms per 128 sequences. Removing step four adds 0.07942 NLL.
D PROMISING on aligned teachers. Independent tied excess 0.17616, LoRA 0.03728.
C Teacher and student share the rotation family. The independent negative lacks this shared geometry. All projections are trained.
U Off-family teachers, near convergence, language modeling and optimized execution remain open.
