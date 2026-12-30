# MA-587

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy with CPU PyTorch and NumPy.

Four simultaneous tasks use identical Gaussian histories and queries. Fit all on soft targets from a two-head teacher for 350 Adam steps. Teacher uses task gains before decoding or independent encoder-decoder pairs. Input dimension 16, cache rank 8, history 16 and vocabulary 32. Only the teacher vocabulary projection is supplied and charged. Shared ignores task, output scales decoded KV, adapter adds a rank-one per-task decoder update, decoder stores four decoders sharing an encoder, independent stores four pairs.

Model header shapes determine the reconstruction rule. Cache bytes include one 8-byte header and all latent rows needed for four tasks. Timing covers joint loaded decode over 256 histories. MACs per history count matrix products including adapter formation amortized over the batch, excluding softmax and elementwise gains. Shared and output reuse the first matrix product. Scores are mean NLL and excess over teacher entropy.
