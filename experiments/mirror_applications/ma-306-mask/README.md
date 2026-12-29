# Holographic mask retrieval
PA31, PA16 and PA11 motivate testing frozen binary masks under bipolar binding. Roll flattened masks by 63 positions per task for a permutation control. The full signed accumulator and one-bit majority use the same deterministic tie break before multiplying by a bipolar address. Every run checks equality of retrieved bits. This separates storage quantization from collisions. Score the oldest n minus one masks after each insertion stage.

Run OPENBLAS_NUM_THREADS=1 PYTHONPATH=source python source/bench.py development then fresh. Timing includes key regeneration and dense masked application. MACs cover application. Mask bits exclude the common 128-byte header and 4096-byte backbone. Both enter total model bytes.
