# MA-1152 · Four-shot conditional envelope flow

PA413 mechanism screen. Use MA-1149 extraction and metadata parser with BUT Speech@FIT ReverbDB 19_06 (Building and Evaluation of a Real Room Impulse Response Dataset). Link data to extracted rooms.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/flow.py development
    python source/flow.py fresh
    python source/diagnose.py

Geometry ridge uses dimensions, coordinates and log distance. Each target comprises 32 successive mean-square blocks relative to whole impulse power in dB. Train affine velocity on linear paths to room-centered geometry residuals. The conditioning code translates generated residuals. Modes vary only this shift. Evaluate eight samples using paired noise and eight Euler steps. The empirical energy score subtracts half the mean pairwise sample distance from mean sample-to-target distance using RMS dB. RMSE compares the sample mean to target per query.

Serialized payload includes header, geometry, velocity and one room. Timings after reload are per query including eight samples over twenty batches, excluding noise generation. MACs count matrix products. Inputs include query geometry and Gaussian noise. Posthoc script records saturation only, with no changes to predictions.
