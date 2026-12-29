# MA-336 | SO(2) roles

PA46 motivates equivariant attention. A planar pair represents a complex number. Complex linear maps commute with global planar rotation, leaving real dot products and causal attention probabilities invariant. Rotate Q alone to change scores and V to change output orientation. Equal-size gains scale Q and V. Free complex multipliers include both operations. Independent equivariant heads have private complex matrices.

Run python source/bench.py development then fresh with CPU PyTorch. NMSE uses the held-out target energy. Collapse repeats the best single head. Equivariance measures relative L2 discrepancy at two angles. Dense MACs cover projections and attention, excluding softmax and weight construction, which are included in timing. Expanded FP32 K/V bytes use the measured output tensor size twice. The teacher is deliberately near the rotation family. Independent dense teachers test mismatch.
