# MA-620

Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy with CPU PyTorch and NumPy.

The supplied Gaussian code multiplies the eight latent channels of a shared tanh interpreter. No optimizer steps. Compare the same 1024 programs and 32 inputs each at two and four codes per bucket. A fixed task-ID modulo rule locates each bucket. Regenerate orthogonal matrices from the stored seed on load. MAP uses diagonal signs, mirror signed permutations and Hadamard independent signs before and after an orthogonal transform. Shrink divides the sign-permute estimate by bucket load.

Error is output squared error divided by output energy. Verified counts programs with individual error ratio at most .05. Corruption measures the code error ratio. Execution timing includes retrieving the whole bank once. MACs count dense products per input and per code separately. No claims about trained or correlated codes.
