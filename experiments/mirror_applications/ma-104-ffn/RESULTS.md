# MA-104
H Shared rank-four residual matches private rank four within .001 aligned excess and improves rank one by .001 with fewer bytes than private rank four.
T [104011, 104012, 104013]. before GELU shared excess 0.00049211 vs private rank4 1.51947e-05, rank1 0.0192784. Model 1600 vs rank4 2688 B. Generated 4.377e-05, untied 1.43e-07. 200 Adam updates for adapters. Mean eval 0.100 vs private rank4 0.101 ms per 512 inputs across four roles.
D PROMISING. Independent residual excess 0.0827704 vs private rank4 0.0268901.
C Aligned teachers share exactly four directions. Ordinary diagonal modulation of low-rank factors implements the same view.
U Learned bases in real language models and near convergence.
