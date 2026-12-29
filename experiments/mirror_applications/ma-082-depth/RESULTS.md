# MA-082
H Two blocks with a shared low-rank basis recover aligned eight-step teacher at lower NLL than simpler shared controls with <=60% untied payload.
T [82011, 82012, 82013]. Shared rank4 excess 0.00040418 at 2816 B, static rank4 3.0186e-05 at 6272 B, dynamic 0.00056179 at 3072 B. Rank1 0.0011177. 300 full batch Adam updates. Mean eval 0.593 vs static rank4 0.456 ms per 512 inputs. Removing step eight adds 0.02604 NLL.
D NOT ESTABLISHED on aligned teachers. Independent excess 0.047963 vs static rank4 0.014165.
C The aligned teacher uses precisely the same factorization. Optimization can still limit recovery at 300 updates. The dynamic control contains this family at zero input modulation.
U Near-convergence, optimizer sensitivity, off-family language modeling and optimized execution remain open.
