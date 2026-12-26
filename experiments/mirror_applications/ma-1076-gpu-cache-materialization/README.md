# MA-1076 · When to store a generated item vector

[Protocol](PROTOCOL.json) · [Status](STATUS.md)

[PA338, DHE](https://arxiv.org/abs/2010.10784) produces an embedding from a deterministic ID transformation and a shared neural network. The extra coordinate here is a learned vector of eight pairwise rotation angles attached to each of the K most frequent training movies. [PA340, TT-Rec](https://arxiv.org/abs/2101.11714) already uses compressed embedding tables and caches frequently accessed vectors. Its [native implementation](../ma-1066-ttrec-role-mirror/source/vendor/FBTT-Embedding/README.md) includes an optimized CUDA kernel and a software cache. A benefit from reusing any frequently requested vector does not isolate the rotation.

Compare two executable forms. The first evaluates the generator and a private coordinate. The second persists the final movie vectors and serves the raw generator only on misses and users. In the second form there is no need to persist the rotation angles. The dense bias and gain controls help identify whether the view represents useful item variation. An unrestricted private replacement learns a full vector with the same deployed vector size. A materialized plain DHE table tests the value of caching alone.

Use [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/) subject to its [research terms](https://files.grouplens.org/datasets/movielens/ml-32m-README.html). Harper and Konstan (2015), *The MovieLens Datasets: History and Context*, doi 10.1145/2827872. All raw data and weights stay in the external private cache. Reuse the [MA-1072](../ma-1072-zipf-private-frontier/README.md) DHE, GMF and baseline implementations only. Train fresh G/H models. No MovieLens 1M labels or prior panel weights.

The worker CPU path measures real file sizes, hit and miss counts, time including lookup and generation, and complete predictions. GPU bandwidth, hardware cache misses, VRAM and optimized TT-Rec performance require separate device measurements.
