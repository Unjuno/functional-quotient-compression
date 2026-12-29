# MA-326 | Four domain softmax heads

PA34 motivates tensorized embeddings. A fixed 16×16 token table is charged to all models. The tied embedding baseline uses its transpose without training. Other models fit domain-specific soft labels on noisy embeddings. Each shared rank-two TT projection has 56 floats. Mirror applies scales and rotations at the middle core. Gain spends the same 32 additional floats on incoming-rank dependent scales across domains. Collapse selects the best single head on evaluation data.

Run python source/bench.py development and then fresh with CPU PyTorch. Decode timing includes lookup, context addition, all weight assembly, domain indexing, projection and softmax. MAC proxies separate dense projection from assembly and exclude elementwise transforms. No cached matrices. This is a synthetic readout test with external domain IDs.
