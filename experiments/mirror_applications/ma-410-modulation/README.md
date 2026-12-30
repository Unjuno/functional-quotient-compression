# MA-410 | Dynamic projections

PA67 motivates conditional kernel mixtures. Compute both linear projections and mix their outputs before causal attention. This equals applying the token-specific weighted matrix. The adapter uses the same two logits to gate a rank-six update. Uniform routing replaces both probabilities with one half. MHA and GQA share the same head dimensions.

Run python source/bench.py development then fresh using CPU PyTorch. Timing includes routing and attention. MACs count projection, router and dense attention products, excluding elementwise operations. Router MACs are included in the total. Payloads include a fixed header and all learned tensors. The stress teacher uses static MHA.
