# MA-064
H Rotated K cache views improve teacher NLL or cache bytes over ordinary absorbed projection controls.
T [64011, 64012, 64013]. K folded max logit difference 5.96e-07, cache 2176 B both. Model 2704 vs folded 2688 B. Aligned excess NLL Mirror 2.961e-15, absorbed 3.405e-15, GQA2 0.003155, MQA 0.01529. Private Mirror 0.1237. Mean eval 0.740 vs folded 0.464 ms per 128 queries.
D FAIL. Static linear cache transformations are redundant with query and output projection changes.
C Group averaging misses structure that ordinary projection folding represents exactly. The shared structure is supplied.
U Token-dependent views, positional operations and measured GPU bandwidth. Redesign subsequent probes around transformations that vary across cached positions.
