# C23 | Combining routed codes with logit correction

Follow C16 for the Gutenberg files, BOOKS directory and environment. Also put Karpathy's char-rnn data/tinyshakespeare/input.txt in BOOKS as shake890. All three hashes are checked. Set PYTHONPATH=source and run python -m unittest discover -s tests, python source/run.py development, python source/run.py fresh and python source/check.py.


Per token per layer, FFN cost is 4096 MACs plus 32 gain multiplications, 16 additions for the input vector. Per-seed fit times include the common training, seeds run concurrently. Serial CPU FP32 inference times are averages of three 31-call medians on 32 windows of 32 tokens, excluding packet loading.
Wideprex adds an unrestricted 16-channel vector to the normalized FFN input at each depth.

The C20 training and packet format are reused. Three known books, unseen contiguous windows. The alphabet is fixed from all three texts. The selector sees only bytes strictly before the 33-byte scoring window. It sums 3L int8 log scores in integer accumulators for history length L. Training uses add-one counts over mixed training inputs. Each routed packet includes an eight-byte UNI1 header with length and alphabet size, then three rows of log scores, then the complete underlying export. Grouped routing and scatter are timed. Timing uses batches from one book at a time, without supplying its identity. Loading is excluded and the reference evaluator materializes independent copies for dispatch, so serialized size does not describe resident memory.

Unsuffixed full and @4 require true labels and are oracle references. The -off and -mean controls use zero and one shared code respectively. Joint is independently trained without a label. Only unknown-label options enter the deployment frontier. The routed controls have more history than the LM itself, so any gain also reflects access to extra context.

Joint-r256 uses LOG1 instead of UNI1 and pays four extra bytes for the validation-selected multiplier. Its inference path uses the same selector as the coded arms, adds the selected row of log scores minus the average row scaled by the stored multiplier to every output, and avoids grouped model dispatch. Validation uses the middle 10 percent of each book. The test pass consumes only the stored multiplier. Timings include the selector and output adjustment. A zero weight reproduces the joint predictions but still pays the routing overhead.

The +log variants use LOG1 packets carrying the corresponding Q4 body and one validation-selected FP32 weight. For each batch, a single routing decision controls both the hidden code and output bias. The output adjustment reuses the stored selector table. Each model selects its own weight from the same grid on the same validation windows. Only gain is primary. No test-based selection.
