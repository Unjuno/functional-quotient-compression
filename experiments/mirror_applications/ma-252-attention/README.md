# QKV role recovery
PA07 motivates testing tied Q and K. We measure the Frobenius norm of S minus its transpose divided by that of S before masking and row normalization. Diagonal query scaling keeps the bilinear form symmetric. A rotation can introduce directional scores. No output layer or learned positions. NLL is cross entropy to teacher probabilities in nats per token.

Cache is the raw float32 key and, only when necessary, value for 128 sequences. Value reconstruction is checked. Timing is full prefill, including view construction. MACs include dense score and aggregation products. Run PYTHONPATH=source python source/bench.py development then fresh with PyTorch CPU.
