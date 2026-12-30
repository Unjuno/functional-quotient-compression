# MA-538

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy with CPU PyTorch and NumPy.

Fit a ReLU sparse autoencoder on 512 Gaussian states with 250 full-batch Adam steps. Use normalized decoder rows as a known program vocabulary. No optimization of memory. Direct values are exact sums of three atoms. Use identical cosine search across modes, with open disabling rejection and soft mixing all programs before rejection. Half stores sparse gains as FP16. Int8 quantizes each direct vector symmetrically. Recall counts accepted correct keys and wrong counts accepted incorrect keys per known query. False is the acceptance rate over unrelated queries. NMSE covers known queries including rejections. Null energy uses the same denominator.

Timing includes loaded search and decoding of all 2048 queries. Value multiplies are per query with soft bank construction amortized. Keys and queries are unit vectors. IDs expand to long on load. Storage is serialized size, not RAM. This synthetic vocabulary guarantees representability and does not test feature discovery.
