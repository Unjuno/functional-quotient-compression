# MA-078
H Periodic rotation matches four-block tying within .001 aligned excess with at least 40% fewer bytes and beats ordinary two-base controls.
T [78011, 78012, 78013]. Aligned excess NLL 5.252e-10 vs best shared 0.01272. Model 2304 vs cycle4 4224 B. Nonperiodic excess 0.031231. 300 full batch Adam updates. Mean eval 2.040 vs cycle4 0.298 ms per 512 inputs. Removing step eight adds 0.02666 NLL.
D PROMISING on aligned teachers. Nonperiodic tied excess 0.034951, LoRA 0.023325.
C Exact period is supplied. Free rotation excess 5.563e-10 aligned and 8.424e-10 nonperiodic at 2432 B. Cycle4 aligned excess 1.083e-08.
U Off-family teachers, near convergence, language modeling and optimized execution remain open.
