# MA-387 | Fixed prompt memory

PA56 motivates prompt banks and PA11 motivates signed binding. Bind each prompt with reproducible random signs and sum within 16 buckets. Unbind by the same signs, then project onto a paid rank-four subspace. Each row uses its integer ID. No raw references are needed to decode. Nearest-source cosine accuracy is an offline diagnostic of cross-talk. NMSE measures reconstruction including projection loss.

Run python source/bench.py development then fresh with single-threaded NumPy. Compare explicit rows, quantization, binding alone and the largest truncated SVD fitting 1280 floats. Timing starts after parsing and includes all row retrieval and sign generation. MACs count matrix products. No training updates.
