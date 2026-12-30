# MA-420 | Domain-conditioned rotary frequencies

PA69 and PA105 motivate modulating rotary channels. A known domain selects two additive rates applied to the high and low frequency halves. Compare fixed frequencies, one domain scaling factor, shared offsets and independent domain offsets. All methods use the same frozen query and key matrices. The stress trajectory reverses only the offset after position 15, leaving training examples identical.

Run python source/bench.py development then fresh on CPU PyTorch. The target is the distribution over key positions seen by the final query. Compare NLL within each length since entropy changes with length. MACs cover projections and scores. Timed inference includes rotation construction and application without caching. The header specifies the base and dimensions.
