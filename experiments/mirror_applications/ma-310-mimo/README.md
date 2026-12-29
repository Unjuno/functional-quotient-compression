# MIMO boundary sharing
PA42 motivates training simultaneous independent examples. Four independent inputs enter a single trunk via a sum of projected inputs, equivalent to concatenating the inputs and stacking the weights. Independent output matrices decode four predictions. Compact variants modulate the input and output matrices separately. Each joint forward uses the trunk once. Never replicate inputs in training. Report agreement diagnostics separately using a repeated test input. In stress the ensemble target averages four distinct teacher outputs.

Run PYTHONPATH=source python source/bench.py development then fresh with CPU PyTorch. MAC proxy covers linear layers. Timings include expansion. Boundary bytes exclude the common 128-byte header and 4096-byte trunk.

## Post-hoc initialization diagnostic
Run PYTHONPATH=source python source/diagnostic.py. Three separate aligned worlds compare zero angles to Gaussian angles of standard deviation 0.2 with the same data and base weights. DIAGNOSTIC.txt records seed, initialization scale, independent NMSE, and replicated-input disagreement. Mean independent NMSE falls from 0.771 to 0.414. Initialization contributes materially to the failure. This unregistered diagnostic leaves the primary FAIL unchanged. A follow-up should compare symmetry breaking in all compact controls.
