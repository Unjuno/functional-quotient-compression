# Shape autotuning
PA11 and Chen et al. (1805.08166) motivate measuring schedules. MA-238 workload with separate role loops, batched last GEMM or flattened last GEMM. Compare to expanded heads for fidelity. Header stores choices for 256 rows then one row. Selection cost includes development controls and checks. Timings include runtime dispatch. No learned capacity claim.

Run OPENBLAS_NUM_THREADS=1 PYTHONPATH=source python source/bench.py fresh with frozen policy.json. Development regenerates the policy and may vary by host.
