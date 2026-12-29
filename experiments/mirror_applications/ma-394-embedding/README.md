# MA-394 | Adaptive input and output roles

PA60 motivates allocating different embedding widths by token frequency. A shared row maps to 16 channels, with band-specific output rotations and scales on adjacent pairs. Compare exact tying, equal-byte channel gains, separate output projections over the same rows, and fully independent adaptive tables.

Run python source/bench.py development then fresh with CPU PyTorch. The objective weights head and tail input bands 3 to 1. Report population NLL over known synthetic bigrams. Timing measures one token to full logits, rebuilding tables without caching. MACs count projections and dot products. Elementwise transformations are included in timing. All deployed FP32 tensors and a fixed header are charged.
