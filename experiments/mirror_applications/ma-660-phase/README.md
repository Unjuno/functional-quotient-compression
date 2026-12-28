# MA-660 · Continuous phase adaptation

PA129 and PA144 mechanism test reopening the CAVIA and TTT pauses. A stream writes eight continuous phases. Apply a real FFT to 17 inputs, rotate the non-DC bins, then invert. Project a normalized complex LMS update back onto the unit circle. Matched controls include a tangent approximation, a direct angular gradient and overwriting phase from the observed cross spectrum. No access to regime IDs.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/phase.py development
    python source/phase.py fresh

Each step predicts the next observation before updating from it. Four 32-step regimes per stream. After Gaussian noise each target has squared norm 17, so per-coordinate MSE equals relative squared error. Gain stress varies non-DC magnitudes before normalization. Mixed stress conjugates the spectral map by an unknown orthogonal matrix. Serialized bytes include version, dimension, method, step and all writable float32 state for one stream. Timings cover prediction, scoring and updates in batches of 16. Spectral methods use four transforms per step in this implementation. No trained initialization.
