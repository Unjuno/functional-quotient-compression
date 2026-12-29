# Layerwise intrinsic coordinates
PA33 motivates a fixed random projection of short codes into weight updates. Each coordinate channel forms a task-by-layer matrix. Compare rank one, rank two, additive, layer-invariant and unrestricted matrices. The fixed backbone and projection are common across arms. The residual NMSE denominator measures teacher change from the unadapted backbone. Ablations revert one layer at a time with no refitting. The 32 KiB deterministic basis cache is reported separately. Timings include weight reconstruction.

Run PYTHONPATH=source python source/bench.py development then fresh with CPU PyTorch and NumPy.
