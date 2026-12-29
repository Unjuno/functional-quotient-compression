# MA-378 | Selective private residuals

PA52 and PA53 motivate specializing nested models. Following MA-376 and MA-377, replace global output calibration with input-dependent private rank-four residuals. Fit a least-squares matrix per width and truncate by SVD. Rank calibration gains on a separate split. Serialize exactly two chosen pairs of factors with their child IDs. Compare the same factors at fixed ends of the width range, all children, no correction and independent fine tuning.

Run python source/bench.py development then fresh with single-threaded CPU PyTorch. Selection is frozen before test queries. All rows repeat timings for the shared training, candidate fitting and separate fine-tuning phases of that world. Each specialist gets 32 extra updates. Each retained slot adds 768 bytes and 192 MACs per example at that width. Bank bytes include a 128-byte header. Calibration gains are diagnostics and are never loaded for inference.
