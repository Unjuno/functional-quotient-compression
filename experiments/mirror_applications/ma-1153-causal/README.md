# MA-1153 · Contractive finite impulse responses

PA407 and PA411 mechanism screen. Follow MA-1149 extraction instructions for BUT Speech@FIT ReverbDB 19_06 (Building and Evaluation of a Real Room Impulse Response Dataset). Link data to extracted rooms. Uses MA-1149 parser.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/fir.py development
    python source/fir.py fresh

Normalize the first 4096 measured samples by absolute sum. Predict 2048 signed taps starting at the first integer sample at or after geometric arrival. Relative phase is retained. The raw eight-mode predictor projects the spatial ridge readout into the shared SVD basis. Mirror additionally divides by max(1, absolute sum), giving a frequency-independent upper bound via the triangle inequality. Nearest and projected private apply the same constraint. Direct predicts mean first tap.

All room tables, shared basis if used and header are serialized. Coordinates and box dimensions are query inputs. All methods execute a common fitting routine including unused candidate intermediates. Times are CPU averages of fifty batches after reload. MAC proxy excludes search and scalar operations. Continuity is a local relative Frobenius change under +1 mm depth. Integer delay can jump outside sampled positions.
