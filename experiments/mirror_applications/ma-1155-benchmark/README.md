# MA-1155 · Measured room rate and quality

PA407–412 motivate a common geometry, retrieval and adaptation screen. Use the MA-1149 extraction instructions for BUT Speech@FIT ReverbDB 19_06 (Building and Evaluation of a Real Room Impulse Response Dataset). Link data to extracted rooms. Uses the sibling MA-1148 field and spectrum metrics.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/bench.py development
    python source/bench.py fresh

Fit ridge on box size, source, receiver, intercept and log distance. Reweight one training carrier by 64 frequency gains then 64 temporal gains. Normalize output energy. Rank one truncates ridge on support residuals. Mirror uses a paid float scale for each set of eight signed DCT coefficients. Segments quantizes eight consecutive group means per domain. Scalar shifts cancel under normalization, so the pre-fresh amendment includes a slope baseline. Nearest uses stored geometry and waveforms. Header, readout, carrier and codes are paid. Query geometry is external. CPU throughput excludes decode, averaged over five batches. MAC count covers readout only. Mono measurements have no listener orientation or absolute microphone calibration. Hotel Room112 has a second box omitted by the common predictor. Tests use provider coordinates, not the flagged conference room.
