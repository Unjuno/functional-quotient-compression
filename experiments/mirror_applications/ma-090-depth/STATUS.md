# MA-090
H Multiplicative role-depth factorization preserves aligned NLL within .001 of free angles while reducing bytes vs free and beating additive by .001.
T [90011, 90012, 90013]. Aligned excess NLL 2.762e-07 vs best shared excluding free 0.01324. Model 2368 vs free 2432 B. Independent angle excess 0.01524. 300 full batch Adam updates. Mean eval 2.025 vs free 1.984 ms per 512 inputs. Removing step eight adds 0.02741 NLL.
D PROMISING on aligned teachers. Independent angle tied excess 0.031457, LoRA 0.021744.
C Teacher and student share the rotation family. Aligned free 1.8943e-09, additive 0.022889. Independent free 1e-12. The aligned teacher has rank one per angle table by construction.
U Off-family teachers, near convergence, language modeling and optimized execution remain open.
