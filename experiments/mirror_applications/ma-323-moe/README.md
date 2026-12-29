# MA-323 | Four top-1 experts

PA36 motivates TT adaptation. Both ReLU FFN projections use rank two with 2×2×4 input and output modes. Mirror rotates and scales the outgoing rank pair per middle mode pair. Gain spends the same eight floats on incoming-rank conditional gains. Independent TT and dense MoE allow private weights. Collapse retains router confidence and uses the best constant expert on test as an optimistic diagnostic.

Run python source/bench.py development then fresh in this directory using single-threaded CPU PyTorch. The timed forward includes reconstruction. build_s isolates weight assembly. MAC proxies count router and selected projections plus separate TT contractions, excluding elementwise transforms and dispatch. Payload includes header and router. This measures synthetic fixed-budget learning.
