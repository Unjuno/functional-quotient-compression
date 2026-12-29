# MA-066
H Rotated KV cache views improve teacher NLL or cache bytes over ordinary absorbed projection controls.
T [66011, 66012, 66013]. KV folded max logit difference 4.77e-07, cache 2176 B both. Model 2720 vs folded 2688 B. Aligned excess NLL Mirror 1.184e-15, absorbed 1.036e-15, GQA2 0.0008289, MQA 0.001257. Private Mirror 0.009421. Mean eval 1.473 vs folded 0.883 ms per 128 queries.
D FAIL. Static linear cache transformations are redundant with query and output projection changes.
C Group averaging misses structure that ordinary projection folding represents exactly. The shared structure is supplied.
U Token-dependent views, positional operations and measured GPU bandwidth. Redesign subsequent probes around transformations that vary across cached positions.
