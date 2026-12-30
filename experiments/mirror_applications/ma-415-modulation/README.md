# MA-415 | Ordered modulation axes

PA63 motivates scale (s), PA20 pair rotation (r), PA78 sparse shear (h). Isolate each axis against identity and the two other individual models before testing composition. Use least squares to estimate a dense transform offline. Extract row norms and pair angles from diagonal blocks. Estimate shear by projecting the last four target columns onto the first four transformed columns. Serialize only the requested factors. The dense control retains the entire transform.

Run python source/bench.py gate, development and fresh in order with single-threaded NumPy. Joint modes use subsets in fixed order. The improvement contrast subtracts the sum of individual NMSE reductions from joint reduction relative to identity. It depends on the loss scale. Timing includes trigonometric functions, which are excluded from multiplication counts.
