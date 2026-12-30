# MA-590

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy with CPU PyTorch and NumPy.

Pretrain 128 cue-state pairs and freeze nanoGPT. At each layer attach one key and value before the state token. Fit all eight prefixes on 96 pairs for 250 updates. Aligned tests hold out states only from adaptation. Stress changes the target permutations so the unobserved outputs cannot generally be inferred. Oracle replays the original cue even in stress, where it is a reference only. It uses the deterministic task ID to token mapping. Reload checks include equivalence to native cue logits.

Mirror is a rank-eight tensor factorization over tasks, layers, key/value type and channels. The MLP is a bias-free tanh hypernetwork. Generation timing covers all eight tasks and decode covers 32 cases with precomputed prefixes. MACs count matrix products, excluding the two elementwise factor products. One materialized task prefix costs 384 B in FP32, separate from serialized weights. No natural-language generalization claim.
