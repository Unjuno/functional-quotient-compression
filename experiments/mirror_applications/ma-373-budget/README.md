# MA-373 | Nested FFN gain placement

PA53 motivates nested FFN widths. Compare multiplying the first 16 hidden activations by width-specific gains against the last 16. These sets coincide at width 16. Wider subnetworks share the initial neurons but have distinct tails. All-active and scalar controls bracket the number of gains. Neutralization sets gains to one without refitting the projections.

Run python source/bench.py development and fresh in this directory with single-threaded CPU PyTorch. Bank bytes and training seconds repeat across widths. MAC counts cover projections and wall time includes scaling and concatenation. Utilization is the squared sum of neuron energies divided by width times their sum of squares. Energy is mean squared hidden activation times squared output weight norm. This does not measure independent capacity.
