# Retention after sparse discovery
PA30 motivates frozen unique blocks. PA16 motivates context binding. This isolates compression using row-norm selection with a known support prior. Each task owns eight sorted rows. Sign and phase superposition pack those rows into the same eight slots, then unbind by the conjugate. Exact scatter retains later collisions in a spill table ordered by task and row. All variants store row IDs. Task ID is supplied. Compare against uncompressed predictions for every task except the latest. Top-one agreement measures retention, not label accuracy.

Run OPENBLAS_NUM_THREADS=1 PYTHONPATH=source python source/bench.py development then fresh. Timings include decoding, gathering and dense application. MAC counts cover application. No claim of full SETA replication.
