# Sign-aware task merges
PA27 motivates trimming the smallest half by magnitude within each task, electing by signed sum, and averaging sign-compatible entries. Resolve ties using the majority of elected signs within each triple. Zero if still tied. Compare in dense and paired angle coordinates. Conflict measures disagreement before trimming. It depends on the coordinate system. Each triple predicts the same inputs for all three member tasks. Score average normalized error and mean worst-member error. Bytes cover the reusable bank. Timing includes merging. MACs cover application.

Run OPENBLAS_NUM_THREADS=1 PYTHONPATH=source python source/bench.py development then fresh.
