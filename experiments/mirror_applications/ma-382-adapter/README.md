# MA-382 | Signed LoRA composition

PA55 motivates fitting signed coefficients on support examples. Use the first adapter's left QR frame and orthonormal right rows, retaining only diagonal coordinates of each projected source. Compare mixing realized matrices, nonnegative regression and multiplying separately mixed factors. The last introduces cross terms even at fixed coefficients. Interference measures discrepancy against mixing the corresponding decoded sources, independent of projection loss.

Run python source/bench.py development then fresh with NumPy, SciPy and OPENBLAS_NUM_THREADS=1. Fit uses least squares with relative cutoff 1e-6 or NNLS. The payload includes coefficients and all required FP32 sources except when compiled directly into 16 dense matrices. Timing includes assembly and prediction. MACs omit elementwise scaling. Code composition is tested separately from stress quality.
