# MA-605

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy with CPU PyTorch and NumPy.

Each example provides 16 data and four context channels. Train on outputs of a fixed linear map plus a conditional residual. Normalize test squared error by target residual energy. Compare static rank four, FiLM on backbone output, shared factors with four linear gains, a mixture of four full matrices, generation of both rank-four factors, and generation of the output factor only. Generated factors use affine maps. Independent Gaussian samples, same minibatches across methods. Aligned and stress teachers match the gain and generated architectures respectively.

Generator MAC excludes bias additions. Apply MAC counts matrix products only. Extra elementwise multiplies per sample are 16 for FiLM, 4 for gains and 64 for basis mixing. Total includes 256 base MAC. Timings over 1024 samples include a separate generator microbenchmark and end-to-end loaded forward. Static generation is empty call overhead. No capacity or natural-data claim.

Post hoc diagnostic. Run PYTHONPATH=source python tests/replay.py. REPLAY.json stores world, initialization offset and NMSE after 2000 steps on aligned targets. Offset 10 repeats original initialization. All nine errors below 3e-12 including world 605012 (0.10609 at step 500). This supports a fixed-budget optimization explanation on structured data only. No gate change.
