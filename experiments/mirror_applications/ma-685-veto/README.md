# MA-685 · Suppression by competitor reflection

PA141 mechanism. MA-640 compared static role vectors. Here the runner-up key changes the write score at query time. All variants retrieve by dot product from normalized keys. If top score a exceeds the threshold but margin over runner-up b is low, reflect the query across the hyperplane normal to the second key. Rectify the new score and divide by a, capped at one. The projection ablation subtracts the competitor component once. The explicit dual control stores a redundant zero suppression table.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/veto.py development
    python source/veto.py fresh

Score the delta only. Correct edits target unit vectors while ambiguous and unrelated prompts target zero. Leakage is mean squared output norm. Full payload includes keys, values, optional suppression, thresholds and header. CPU timings average 20 batches after decoding. MAC proxy counts key and rescoring dot products, excluding sorting and elementwise operations.
