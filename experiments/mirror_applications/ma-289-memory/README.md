# Context-conditioned delta memory
PA25 motivates the unit-rate delta update. Transform the key in both prediction and correction during writes. Read-only transforms affect queries exclusively. Four contexts reuse identical query keys with different values. Eight overwrites follow sixteen initial writes. Report updated and untouched errors separately. Timed batches include all writes and final reads. MAC proxy counts delta and query products. No optimizer. The common regenerated code cache is separate. Each state can be queried from the serialized bytes and supplied keys alone.

Run OPENBLAS_NUM_THREADS=1 PYTHONPATH=source python source/bench.py development then fresh using NumPy.
