# MA-105
H Shared rank-four residual matches private rank four within .001 aligned excess and improves rank one by .001 with fewer bytes than private rank four.
T [105011, 105012, 105013]. after GELU shared excess 0.000258478 vs private rank4 2.17332e-05, rank1 0.022379. Model 1600 vs rank4 2688 B. Generated 3.2645e-05, untied 3.6866e-11. 200 Adam updates for adapters. Mean eval 0.090 vs private rank4 0.134 ms per 512 inputs across four roles.
T Supplement across both conditions. Folded shared 1472 B vs private 2176 B. Maximum logit difference 2.056e-06. Mean folded eval 0.078 vs 0.072 ms.
D PROMISING. Independent residual excess 0.143227 vs private rank4 0.0261706.
C Aligned teachers share exactly four directions. Ordinary diagonal modulation of low-rank factors implements the same view.
U Learned bases in real language models and near convergence.
