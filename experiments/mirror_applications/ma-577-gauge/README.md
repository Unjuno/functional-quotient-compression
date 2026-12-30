# MA-577

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy with CPU PyTorch and NumPy.

Distill a synthetic two-matrix MLP. Freeze it and rotate after ReLU with signed Hadamard and sixteen planar rotations. The inverse folds into the second projection. Calibrate common or separate angles by coordinate search. Mirror adds one scalar offset to all sixteen angles per precision. Tiny fits just this offset. This is restricted calibration, not full SpinQuant. Both weights and activations use symmetric signed levels with one unused pattern. Calibration minimizes summed squared output error, equivalent to mean NMSE on the shared batch.

Curve, singles and seconds follow 2,3,4,8 bits. Bundle stores the FP32 first layer once plus four separately packed second projections and scales. Singles are standalone payloads. No single packed weight claim. Reload expands weights and rotations in FP32. MAC per example counts both dense maps and dense rotation. Timing includes activation quantization on 1024 examples, excludes unpacking. No low-bit kernel speed claim. Stress reuses fits on shifted queries.
