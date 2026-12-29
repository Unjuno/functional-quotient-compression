# MA-324 | TT head views

PA36 motivates adapting tensor trains. Each Q/K/V uses its own shared rank-two train. Heads rotate and scale outgoing middle-core rank pairs or spend equal bytes on incoming-rank dependent gains. Compare fully private TT and dense weights, tied heads and two-group GQA. The synthetic task reads concatenated heads directly. Repeating the best one tests head utility with optimistic test-set selection.

Run python source/bench.py development then fresh from this directory on CPU PyTorch. Dense MAC proxy includes expanded GQA projections and attention. Separate contraction MACs omit elementwise transforms. Timed inference includes all construction. Cache counts expanded K/V for the evaluated batch, so native grouped cache savings remain untested.
