# C34 | Alternate book replication

Follow C16 for the Gutenberg files, BOOKS directory and environment. Also put Karpathy's char-rnn data/tinyshakespeare/input.txt in BOOKS as shake890. All three hashes are checked. Set PYTHONPATH=source and run python -m unittest discover -s tests, python source/run.py development, python source/run.py fresh and python source/check.py.

C27 books and joint training and fixed targets. Mode suffix denotes the number of C31 pair features. Hard uses a single row. Soft takes a softmax-weighted mean of three rows using the selected temperature, adding a three-way softmax and three times vocabulary size MACs per window. The reported accuracy is top-one classification before mixing. Each arm selects the multiplier and, where applicable, temperature on validation only. The selector sees only preceding bytes.

A four-byte tag distinguishes hard or soft and presence of bigrams. The C31 header, table and self-describing backbone packet are followed by a float scale, optional float temperature and optional 162-byte feature list. CPU timing includes selection but excludes loading. No claim about resident RAM or native low-precision compute.
C33 confirmed the combination on a different corpus. This run retrains on the earlier C27 texts. The interaction is the reduction from soft selection with bigrams minus the reduction without them. Independent validation tuning is included in both effects.
