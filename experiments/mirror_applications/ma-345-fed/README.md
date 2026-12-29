# MA-345 | Circular client interpolation

PA40 motivates a learned embedding-to-weight network. All methods see only the eight anchor weight snapshots. The unseen clients are known midpoints around a circle. Normalize the linear midpoint of two PCA codes to their mean population radius. Compare vanilla interpolation in code and weight space, nearest left anchor, a learned hypernetwork and Fourier regression. Independent weights remove the circular structure.

Run python source/bench.py development then fresh using CPU PyTorch. All adaptation uses the same support-only gradient on the decoded 16×8 matrix with mean squared loss per client. Query probes never update weights. The primary payload includes grid, model and required anchor codes. Saving all eight adapted matrices instead costs 4224 bytes. Timing covers decoding and prediction. MAC counts omit elementwise operations and normalization.
