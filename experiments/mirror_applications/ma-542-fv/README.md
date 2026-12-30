# MA-542

CPU PyTorch and NumPy. Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy.

Train the native MA-541 architecture on 128 primitive transitions for 500 Adam steps. Split by state for extraction only. The wrong operator enters the second token. The first token sees the operator only through attention. Replace one or both preprojection outputs at that token, and recompute downstream logits. Exact uses a second clean attention call as an oracle and checks logits against the original implementation. Full uses clean task averages. Shuffle assigns a different task mean. Stress changes the corrupt operator on the same model, not an independent replication.

FP16 truncated uncentered SVD factors cost 192 bytes vs 224 bytes for row-scaled int8. Both are decoded after loading, using FP32 arithmetic. Header and all executor weights are charged. MACs include both-token QKV, first-token attention and downstream linear maps, plus reconstruction where applicable. Times include the corrupt path and replay over 64 cases. No extraction cost in inference.
