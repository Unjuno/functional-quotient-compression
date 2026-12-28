# MA-1150 · Pole coefficient sharing

PA411 mechanism screen. Follow MA-1149 README to extract BUT Speech@FIT ReverbDB 19_06 (Building and Evaluation of a Real Room Impulse Response Dataset) then link data to the extracted rooms. Uses the sibling metadata parser and its fresh hash manifest for exclusions.

    export OPENBLAS_NUM_THREADS=1 PYTHONPATH=source
    python -m unittest discover -s tests
    python source/run.py development
    python source/run.py fresh

Each pole contributes exp(-ikr)/r at sound speed 343 m/s. No additional physics residual. Ridge fitting uses complex pressure. Pruning retains the direct and two strongest reflected poles and refits. Shared variants average seven dense complex coefficients across three calibration sources per frequency, then adapt by a scalar or three frequency-independent gains per role. Rank one applies SVD after private pruning. All positions, shared bank, selected indices where needed, coefficients, lengths and headers are in a three-role byte stream. Receiver coordinates are external queries. Decode once, then time 200 batches of six on CPU. Compute proxy counts complex pole-frequency terms. Training stages count batched solves and factorizations. Runs include hashes of metadata and RIR, payloads, total fit time and per-room scores. Complex NMSE is a supplementary metric.
