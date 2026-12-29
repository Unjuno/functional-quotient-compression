# MA-069
H Rotated KV cache views improve teacher NLL or cache bytes over ordinary absorbed projection controls.
T [69011, 69012, 69013]. KV folded max logit difference 4.77e-07, cache 1168 B both. Model 3232 vs folded 3200 B. Aligned excess NLL Mirror 1.66e-06, absorbed 1.66e-06, GQA2 0.01111, MQA 0.0341. Private Mirror 0.09109. Mean eval 1.255 vs folded 0.579 ms per 128 queries.
D FAIL. Static linear cache transformations are redundant with query and output projection changes.
C Group averaging misses structure that ordinary projection folding represents exactly. The shared structure is supplied.
U Quantization after rotation and GPU bandwidth. Next isolate quantizer orientation.
