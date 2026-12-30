# MA-593

CPU PyTorch and NumPy. Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy.

Train 128 clean prompts then freeze nanoGPT. Fit input shifts on 96 prompt-state pairs. Test on the 32 remaining pairs. No further training after compaction. Sign-permute, MAP diagonal signs and block Hadamard with signs bind shifts into sums indexed by task ID modulo bucket count. The single bucket control uses sign-permute. Stress halves four buckets to two on identical fits. SVD stores rank three at the same bytes as four buckets. Int8 includes a scale per prompt.

The binding seed and bucket count are in the header. Regenerate dense binding matrices at load. Timing includes retrieving eight prompts separately from applying them to all 32 examples. MACs count implemented dense products, excluding 192 int8 rescaling multiplies. NMSE measures reconstruction interference relative to private shift energy. Known IDs, no key search or continual updates.
