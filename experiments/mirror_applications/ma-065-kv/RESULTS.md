# MA-065
H Alternating V rotations improve over fixed projection folding at lower cost than grouped pooling.
T [65011, 65012, 65013]. V segmented max logit difference 5.96e-07, cache 2176 B both. Model 2708 vs segmented 2708 B. Aligned excess NLL Mirror 1.184e-15, segmented 1.332e-15, GQA2 0.01993, MQA 0.01115. Private Mirror 0.09224. Mean eval 1.270 vs segmented 0.684 ms per 128 queries.
D FAIL. Alternating V beats a fixed view but segmented pooling matches.
C One static projection cannot implement both signs. Linearity allows rotation after separate even and odd weighted sums. The shared structure is supplied.
U Token-dependent views, positional operations and measured GPU bandwidth. Test content-dependent selection.
