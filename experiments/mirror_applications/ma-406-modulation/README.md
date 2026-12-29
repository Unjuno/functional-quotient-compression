# MA-406 | Conditional attention

PA65 motivates input modulation with output-column normalization. PA63 motivates affine modulation of projected channels. A supplied context selects one of four roles. The paired control omits normalization while retaining the same gains. IA3-style K/V scaling and private QKV weights provide additional controls. The optimistic constant-context diagnostic selects the best single role on evaluation data.

Run python source/bench.py development and then fresh with CPU PyTorch. The header and all learned tensors are charged. Timed inference constructs all four modulated matrices, indexes them and computes causal attention. MACs count projection and attention products. Assembly multiplications count input scaling only. Timing also includes normalization and elementwise operations.
