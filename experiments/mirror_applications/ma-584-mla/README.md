# MA-584

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy with CPU PyTorch and NumPy.

Distill one query over 16 history states from a random two-head attention teacher. The task is next-symbol distribution matching over 32 symbols. Error is soft-target NLL minus teacher entropy. Fit in FP32 and audit via actual serialized FP16 caches. Mixed-energy and uniform worlds train separately. Each run scores 256 new histories.

Adaptive stores four coordinates for every token and eight extra for the eight largest input norms. Mirror learns separate gains on the shared four coordinates for each group and eight gains on the extension. Random uses random slots without gains. One common eight-byte record header reserves two bytes for a token mask even in fixed mode. A dedicated fixed layout could save those two bytes. Cache sizes are per sequence, model sizes are separate. Training uses both ranks with a whole-prefix decision. No per-token future access is assumed beyond the available prefix.

Decode timing starts after cache load and includes reconstruction, scatter, attention and vocabulary projection. MACs per sequence omit routing norm computation, top-k, gain scaling and softmax. Full stores K/V directly, so rank 32 means the uncompressed combined dimension.
