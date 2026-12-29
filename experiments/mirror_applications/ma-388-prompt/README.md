# MA-388 | Packet prompt planning

PA56 motivates a prompt pool and PA10 motivates latent-conditioned parallel generation. Four equiprobable branches emit three positions each. One sampled branch is supervised per training context. The first token identifies the branch. Audit marginalizes branch probabilities before scoring each complete target path. Validity counts modal predictions in support. Coverage counts distinct supported targets recovered.

Run python source/bench.py development then fresh on CPU PyTorch. A rank-two code generates the hidden offset shared across positions. Compare explicit shared offsets, separate offsets per position and no offset. All decoder and prompt tensors plus the header are charged. Timing includes prompt construction and logit generation. Matrix MACs separate per-batch prompt construction from per-context projections.
