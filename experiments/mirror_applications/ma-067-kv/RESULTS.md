# MA-067
H Continuous token V rotation improves NLL or bytes over two gated value pools.
T [67011, 67012, 67013]. V gated max logit difference 4.77e-07, cache 2176 B both. Model 2704 vs gated 2704 B. Aligned excess NLL Mirror 0, gated 1.184e-15, GQA2 0, MQA 0.03079. Private Mirror 0.09939. Mean eval 1.184 vs gated 0.597 ms per 128 queries.
D FAIL. Continuous token V rotations distribute over two gated pools.
C The gated implementation uses identical phase information. This rejects execution uniqueness only, with two distinct V roles.
U GPU bandwidth and nonlinear key scoring remain open. Move the next decode probe before softmax.
