# MA-103
H Factored activation mixing preserves aligned excess within .001 of full table and beats single-axis mixing by .001 with fewer bytes.
T [103011, 103012, 103013]. Additive mixture excess 0.00423746 vs full 0.00499975, best single axis 0.00536544. Model 1232 vs 1408 B. 200 full batch Adam updates. Mean eval 0.158 vs full 0.158 ms per 512 inputs across four roles.
D PROMISING. Independent mixture excess 0.0107468 vs full 0.00642312.
C Additive teacher logits favor the same parameterization. The 176 B saving comes entirely from sharing offsets.
U Learned bases, larger roles and real language modeling.
