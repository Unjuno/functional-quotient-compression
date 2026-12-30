# C32 | Soft domain addresses

Place pg84.txt, pg1661.txt and pg2701.txt in BOOKS from https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt. All three hashes are checked. Set PYTHONPATH=source and run python -m unittest discover -s tests, python source/run.py development, python source/run.py fresh and python source/check.py.

C30 joint training and fixed targets. Mode suffix denotes the number of C31 pair features. Hard uses a single row. Soft takes a softmax-weighted mean of three rows using the selected temperature, adding a three-way softmax and three times vocabulary size MACs per window. The reported accuracy is top-one classification before mixing. Each arm selects the multiplier and, where applicable, temperature on validation only. The selector sees only preceding bytes.

A four-byte tag distinguishes hard or soft and presence of bigrams. The C31 header, table and self-describing backbone packet are followed by a float scale, optional float temperature and optional 162-byte feature list. CPU timing includes selection but excludes loading. No claim about resident RAM or native low-precision compute.
