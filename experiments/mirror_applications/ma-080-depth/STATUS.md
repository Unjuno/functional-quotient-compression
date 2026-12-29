# MA-080
H Periodic rotation matches two-block tying within .001 aligned excess with at least 40% fewer bytes and beats ordinary single-base controls.
T [80011, 80012, 80013]. Aligned excess NLL 1.486e-12 vs best ordinary single-base 0.0181. Model 1184 vs cycle2 2176 B. Nonperiodic excess 0.046425. 300 full batch Adam updates. Mean eval 2.582 vs cycle2 0.354 ms per 512 inputs. Removing step eight adds 0.01692 NLL.
D PROMISING on aligned teachers. Nonperiodic tied excess 0.04779, LoRA 0.033616.
C Exact period is supplied. Free rotation excess 9.497e-13 aligned and 1.155e-13 nonperiodic at 1408 B. Cycle2 aligned excess 2.916e-08.
U Off-family teachers, near convergence, language modeling and optimized execution remain open.
