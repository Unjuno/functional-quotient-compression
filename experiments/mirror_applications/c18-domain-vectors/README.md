# C18 | Domain vectors

Follow C16 for the Gutenberg files, BOOKS directory and environment. Also put Karpathy's char-rnn data/tinyshakespeare/input.txt in BOOKS as shake890. All three hashes are checked. Set PYTHONPATH=source and run python -m unittest discover -s tests, python source/run.py development, python source/run.py fresh and python source/check.py.

The C16 two-layer nanoGPT has one shared 128-hidden FFN. Each coded model stores three 32-float FP32 codes with the shared INT8 export and a domain directory. Known labels are inputs. The separate baseline stores three exports including headers. Each code is evaluated on its own text and both other texts. Swap penalties are the within-text average wrong-code NLL minus correct NLL. The balanced random gain maps each book to each code 33 times. Joint trains without labels on the identical ordered batches. Full adapts three separate copies of the initial mixed model. No new corpus generalization is inferred.

Per token per layer, FFN cost is 4096 MACs plus 32 gain multiplications, 16 additions for either vector control. Per-seed fit times include the common training, seeds run concurrently. Serial CPU FP32 inference times are averages of three 31-call medians on 32 windows of 32 tokens, excluding packet loading.
Wideprex adds an unrestricted 16-channel vector to the normalized FFN input at each depth. Widepost adds it to the FFN output before the residual sum. Both are initialized at zero and have the same storage as pair gains.
