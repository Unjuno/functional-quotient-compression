# Routed sparse subnetworks
PA31 and PA02 motivate task-specific masks with input-based selection. This is a single-layer compression proxy with known training clusters. The same nearest-centroid router selects 16 of 32 input rows for each arm. Private stores selected rows only. Other arms share the mean of active values at each site. The cyclic code uses a first-mask template and one shift byte per expert. The correction arm adds flattened differing bit positions as bytes. Explicit and corrected predictions must agree exactly.

Run OPENBLAS_NUM_THREADS=1 PYTHONPATH=source python source/bench.py development then fresh. Timings include routing and reconstruction. Each query uses 256 expert weights and 256 router MACs. Only the oracle diagnostic supplies route IDs.
