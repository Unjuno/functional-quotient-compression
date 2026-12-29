# Eight divergent branches
PA11 and BatchEnsemble motivate compact role transformations. Here rotations after the second product precede ReLU. Expanded heads fold rotations into the second matrix. The share and repeat variants use identical per-role loops and differ in reuse of two products. Pack also vectorizes across roles. Dense MACs exclude rotation arithmetic and allocation, included in timed forwards. Derived trig cache reported separately.

Run OPENBLAS_NUM_THREADS=1 PYTHONPATH=source python source/bench.py development then fresh in this directory. No learning or independent capacity inference.
