# MA-384 | Joint key and prompt compression

PA56 motivates a pool queried without task IDs. One uncentered SVD shares row scores across keys and values. Compare separate SVDs and compressing only one field, full storage and row-wise int8. The oracle uses the true row for every query. Routed error includes wrong choices. The change in old accuracy after adding 32 rows includes competition and any basis change. It is not a measurement of gradient forgetting.

Run python source/bench.py development then fresh with single-threaded NumPy. The offline fit uses raw snapshots. Inference requires only serialized arrays and the 128-byte header. Timed calls include reconstruction, cosine search and gathering. MACs count matrix products. Initial and final banks are measured independently.
