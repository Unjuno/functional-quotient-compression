# MA-843 · Reversible score reflection

PA227, PA135 and PA136 mechanism. In response to the MA-841/842 diagnostic, change the response nonlinearly at query time. For selected target scores above .6 reflect around .35. Evaluate the trigger on the original score again for restoration. The clamp places triggered scores just below the null threshold. Clamp and mask restore from retained base responses. ROME-style subtraction uses existing keys as rank-one directions. MEMIT-style simultaneous correction enforces zero diagonal target scores by a minimum-norm solve. Fisher proxy uses the regularized second moment of other keys. SVD truncates the simultaneous correction.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/veto.py development
    python source/veto.py fresh

The payload includes all 64 keys, target IDs, schema, thresholds, enable flag and stored factors. Keys are also the classifier rows. A fixed null score competes with recall. Suppression is measured among initially correct target queries. Neighbor keys are paired at cosine .75. MSE averages over all 64 scores. Timings average twenty batches after reload, excluding cycle checks. MACs cover matrix products.
