# MA-340 | Cyclic packet branches

PA10 motivates a shared latent across three predictions and PA46 motivates a group action. The first token identifies one of four equally likely paths. During training one supervised branch is sampled per context. At inference the model emits all four branches. Joint NLL averages over true paths after marginalizing predicted branches, with optimum log(4). Validity counts modal predictions in support. Coverage counts distinct target paths hit. The stress teacher breaks cyclic symmetry after token one.

Run python source/bench.py development then fresh with single-threaded CPU PyTorch. MACs count linear operations, timing includes logit permutation and excludes scoring. Payload includes a fixed header, FP32 model and any explicit permutation table. A deterministic roll requires no learned state. This screen tests a known symmetry at fixed updates.
