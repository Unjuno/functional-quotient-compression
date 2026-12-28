# MA-988 | PA288 and PA289 causal fallback

Use NumPy, OPENBLAS_NUM_THREADS=1 and PYTHONPATH=source in a scratch checkout. Run
`python -m unittest discover -s tests`, `python source/causal.py development`, `python source/causal.py fresh`.

Fit each site's leading right singular vector. A second SVD compresses the 16 vectors to rank two. Only the noisy current observation enters the gate and private phase quantizer. Phase feedback packs two nibbles per byte. Serialized state reserves a four-byte mutable slot per site or one byte for a grid index. Online traffic is separately charged. Static methods need no feedback. The grid is analytic. All gated methods spend one flag bit. Compute is eight complex MACs for the gate and 512 per grid fallback or eight phase quantizations. CPU microseconds cover decision and beam generation only. Static outputs are broadcast views. Evaluation uses the next channel at 10 dB. Aggregate rate sums 16 orthogonal link rates after per-link feedback airtime.
