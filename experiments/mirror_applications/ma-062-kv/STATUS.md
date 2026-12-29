# MA-062
H Rotated KV cache views improve teacher NLL or cache bytes over ordinary absorbed projection controls.
T [62011, 62012, 62013]. KV folded max logit difference 5.96e-07, cache 4224 B both. Model 3232 vs folded 3200 B. Aligned excess NLL Mirror 1.776e-15, absorbed 2.665e-15, GQA2 0.01301, MQA 0.03598. Private Mirror 0.09075. Mean eval 1.267 vs folded 0.712 ms per 128 queries.
D FAIL. Static linear cache transformations are redundant with query and output projection changes.
C Group averaging misses structure that ordinary projection folding represents exactly. The shared structure is supplied.
U Token-dependent views, positional operations and measured GPU bandwidth. Redesign subsequent probes around transformations that vary across cached positions.
