# Kronecker expert views
PA23 motivates decomposing each FFN matrix into two factors. Compare independent dense, independent Kronecker, a single tied Kronecker FFN, per-expert right-factor row scales and paired scaled rotations. The learned router selects one expert and multiplies by its confidence. Force each expert ID in turn without changing confidence and report the best collapsed NMSE. Compact arms share identical initialization. All effective matrices are reconstructed before indexing. Active MACs include the router and selected expert. Build multiply counts exclude trigonometry, included in latency.

Run PYTHONPATH=source python source/bench.py development then fresh on CPU PyTorch.
