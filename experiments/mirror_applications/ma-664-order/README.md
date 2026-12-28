# MA-664 · Selective transition order

PA145 mechanism. The 2026-11-04 SSM diagnostic paused static factor codes. Here scalar input selects the order of two noncommuting orthogonal operators. The teacher scales the product by .85 and adds task-specific drift with nonzero singular values .08. Students know the shared operators and observe 32 transition matrices per task. The largest change identifies a threshold interval. Predict with its midpoint. All dynamic variants share this estimate.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/order.py development
    python source/order.py fresh

Estimate private drift from the first observation then keep leading singular factors or largest entries. The static control instead approximates mean dynamics. Compressed runtime weights use float32, sparse indices uint8. State is 16 float64 values per task, 2048 live bytes for 16 tasks. Four timed rollouts after reload. Count matrix products and private corrections, excluding routing and scalar scaling.
