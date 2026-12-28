# MA-1149 · Geometry and material code

PA410 motivates room-conditioned propagation. This mechanism screen predicts descriptors directly using a ridge readout. The six image features are log distances to source reflections across the three pairs of opposing rectangular walls. Additional features are log direct distance, log volume, three binary material flags and furnishing fraction. The compact variant stores dimensions rounded to centimeters in three uint16 values, packed flags and one percentage byte. Float uses seven float32 values. Query source and microphone positions are external inputs to all methods. Headers, a single target room descriptor, the nonlinear projection seed where applicable and every float32 readout weight are serialized. No observations retained for inference.

## Replay

BUT Speech@FIT, Building and Evaluation of a Real Room Impulse Response Dataset, BUT ReverbDB release 19_06 (Apache 2.0). Use a clean extraction directory. The original streaming run used increasing tmpfs inode order, equivalent to the explicit archive order manifest written by the replay script. Each input hash covers original metadata bytes followed by the corresponding WAV. See https://merlin.fit.vutbr.cz/ReverbDB/read_me.txt for caveats. No WAV redistribution.

    curl -fsSL https://merlin.fit.vutbr.cz/ReverbDB/BUT_ReverbDB_rel_19_06_RIR-Only.tgz | gzip -dc | python source/stream.py
    ln -s rooms data
    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/topology.py development
    python source/topology.py fresh

The first complete descriptor per room sets the reference. Inconsistent room descriptions are skipped. Tests use all 32 queries in one CPU batch averaged over 200 calls after decoding. MACs cover linear layers only. Timing includes feature transforms and regeneration of the random projection. RT60 is three times the decay interval between -5 and -25 dB on the one-second energy curve. Peak-aligned DRR and C50 are approximations. Absolute errors are averaged within fold and then across rooms. No independent capacity, material causation or native model claim.
