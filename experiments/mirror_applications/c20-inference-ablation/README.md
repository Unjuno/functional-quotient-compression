# C20 | Inference ablations

Follow C16 for the Gutenberg files, BOOKS directory and environment. Also put Karpathy's char-rnn data/tinyshakespeare/input.txt in BOOKS as shake890. All three hashes are checked. Set PYTHONPATH=source and run python -m unittest discover -s tests, python source/run.py development, python source/run.py fresh and python source/check.py.

The C16 two-layer nanoGPT has one shared 128-hidden FFN. Each coded model stores three 32-value codes with the shared INT8 export and a domain directory. Known labels are inputs. The separate baseline stores three exports including headers. Each code is evaluated on its own text and both other texts. Swap penalties are the within-text average wrong-code NLL minus correct NLL. The balanced random gain maps each book to each code 33 times. Joint trains without labels on the identical ordered batches. Full adapts three separate copies of the initial mixed model. No new corpus generalization is inferred.

Per token per layer, FFN cost is 4096 MACs plus 32 gain multiplications, 16 additions for the input vector. Per-seed fit times include the common training, seeds run concurrently. Serial CPU FP32 inference times are averages of three 31-call medians on 32 windows of 32 tokens, excluding packet loading.
Wideprex adds an unrestricted 16-channel vector to the normalized FFN input at each depth.

For each seed the three variants of each coded model have matching core hashes. The @4 arm pays for three per-domain scales and packed codes. The -mean arm pays for one scale and one packed code, averaged before quantization. Both use C19's identity-centered format. The -off arm retains only the core, in the joint packet format. It differs from joint in training history. In all cases the domain table is included. The random mapping is a diagnostic, outside the primary gate.
