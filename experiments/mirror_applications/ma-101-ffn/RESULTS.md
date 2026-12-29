# MA-101
H Signed soft threshold beats opposed ReLU gates by .001 aligned excess at equal bytes.
T [101011, 101012, 101013]. soft_threshold aligned excess 0.0106842 vs equivalent gate 0.0106842. Both 1408 B. 200 full batch Adam updates. Mean eval 0.097 vs control 0.081 ms per 512 inputs across four roles.
D FAIL. Independent excess 0.0466531 vs 0.0466531.
C Opposed ReLUs express the same threshold at fixed weights. Ordering can affect numerical optimization.
U Longer training and real language modeling.
