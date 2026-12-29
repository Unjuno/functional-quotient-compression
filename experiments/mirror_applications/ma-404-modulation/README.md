# MA-404 | Position-dependent normalization

PA64 motivates location-specific affine coefficients. Apply layer normalization across channels at each position. Predict scale offsets, shifts and optionally adjacent-channel coefficients using 32 position codes. Fit by least squares followed by truncated SVD. Compare full and compressed diagonal modulation, mismatched neighborhoods, independent paired coefficients and dense affine maps. Stress removes low-rank structure but retains adjacent coupling.

Run python source/bench.py development then fresh with single-threaded NumPy. Position-major batches contain 512 sequences of length 32. Forward times include normalization, reconstruction and modulation. Arithmetic counts cover modulation and coefficient assembly only. No iterative optimization. The deployed header and arrays are charged.
