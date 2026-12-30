# MA-549

CPU PyTorch and NumPy. Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh from a scratch copy.

Train clean nanoGPT on 128 primitive transitions for 500 Adam steps. Freeze and fit eight additive cue vectors at the first block for 150 steps on 64 examples. Hold out half the states from intervention fitting only. Each test batch has 2048 queries. Repetitions sample noise and are not independent worlds.

Binary uses three bits. Repeat uses seven, triple nine, onehot eight. Random samples distinct seven-bit words. Simplex uses all seven nonzero linear forms of three bits. Each mode stores its complete packed book. Decode with nearest Hamming distance then apply the same intervention. Bit flips use common random numbers. Stress substitutes valid incorrect task IDs before encoding. No trained router. Loaded timing includes decoding and LM inference, excludes query generation. MACs cover matrix products. Code comparisons count bit differences.
