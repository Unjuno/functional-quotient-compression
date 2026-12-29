# MA-150
H Time-indexed row replacements preserve recall within .01 and beat ordinary snapshot delta replay by 5% throughput at equal bytes.
T [150011, 150012, 150013]. Aligned recall 96.110% vs full 96.110%, 45232 vs full 131200 B, 1.0122x equal-byte replay. Stale recall 96.377% vs latest 0.855%. Dense update bytes 106912. Aligned queries/s {'mirror': 2921372, 'full': 2933668, 'replay': 2687924, 'latest': 3297750, 'map': 2290874, 'walsh': 1914867}.
D NOT ESTABLISHED on aligned.
C Ordinary replay reconstructs the same snapshots. Gather overhead is specific to this batched CPU implementation.
U Streaming updates and irregular time queries.
