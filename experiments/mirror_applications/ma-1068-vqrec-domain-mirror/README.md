# MA-1068 — VQ-Rec domain Mirror residual

**Hypothesis:** a compact domain View over VQ-Rec's shared item-code table can improve cross-domain and cold-start sequential recommendation over native VQ-Rec and generic adapter controls while using fewer complete serialized bytes than independent domain-specific item representations.

**Mirror insertion:** this experiment adds `m` to the VQ-Rec item-code decode/readout so that unseen domains can obtain distinct logical catalog embeddings without copying the shared quantized item representation.

Prior art: PA341; official source `RUCAIBox/VQ-Rec` HEAD at inspection `298184509f206df44bb1809895cbe5a5e4a7d7be`. No model training or data evaluation was run. The official README requires PyTorch 1.11, CUDA 11.3, and faiss-gpu 1.7.2, with processed UniSRec datasets hosted on Google Drive/Baidu rather than in the repository.
