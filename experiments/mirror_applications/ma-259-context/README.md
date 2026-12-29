# Projected adapter retrieval
PA16 and PA18. Following MA-256, project onto the repeated group subspace before applying adapters. Concatenate A and transposed B along columns. Sum phase-bound factors, conjugate by task, average across groups, and tile to reconstruct. Direct mean stores each task group average without superposition. VeRA fits rank and output scales to exact target matrices with a seeded Gaussian basis. Projection MACs omit unbinding and scaling included in latency. Storage excludes deterministic caches reported separately.

Run OPENBLAS_NUM_THREADS=1 PYTHONPATH=source python source/bench.py development then fresh with PyTorch CPU and NumPy.
