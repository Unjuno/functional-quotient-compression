# MA-676 · Pruning reflected atoms

PA149 and PA126. The LoRA family pause concerns ordinary linear dictionary aliases. Each learned rank-one atom here folds its scalar input at a task threshold before applying the task gain and output vector. This is a tied pair of rectifiers. The sigmoid gate multiplies the original scalar by the sigmoid of the shifted scalar. ReLU uses the positive branch only. Standard linear dictionary pruning omits thresholds.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/fold.py development
    python source/fold.py fresh

Importance is mean squared hidden contribution times squared output vector norm. Physically slice all matrices after 300 steps and refit for 200. Reset Adam for all controls. Save contiguous surviving weights with three header bytes. CPU time includes 100 prediction batches after reload. MACs count both projections. Training times include initialization and first optimizer startup.
