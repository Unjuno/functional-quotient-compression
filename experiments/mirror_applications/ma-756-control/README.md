# MA-756 · State-dependent control projection

PA194 and PA04 mechanism screen. The November diffusion family diagnostic excluded static shared coefficient aliases. Here projected control rotates with the first four noisy hidden coordinates before expansion. At fixed control input the injected vector varies with the noisy image. Compare state-dependent sigmoid and shear at the same size plus static gains and independent rank-eight pairs.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/control.py development
    python source/control.py fresh

Use scikit-learn digits, first 1200 train, next 200 validation, final 397 test. Controls derive from clean images. Reapply the specified condition to each reconstruction to measure consistency. Train a 64-wide hidden ReLU predictor for 400 steps then freeze it. Fit each adapter on identical noisy batches. Float32 weights and shape header are paid. CPU time per condition averages thirty joint batches. Shared input projection reused, no-control output broadcast. MACs count matrix products only.
