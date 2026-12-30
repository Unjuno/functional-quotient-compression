# C31 | Sparse bigram selection

Place pg84.txt, pg1661.txt and pg2701.txt in BOOKS from https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt. All three hashes are checked. Set PYTHONPATH=source and run python -m unittest discover -s tests, python source/run.py development, python source/run.py fresh and python source/check.py.

Use the C30 joint training and fixed three-book target grid. The correction multiplier is selected once on validation by unigram routing and reused. Only the routing decision changes. Accuracy and NLL weight each book equally. Label inference uses preceding bytes only. FFN cost remains 4096 MACs per layer and token. Bigram scoring adds 255 pair indices and 765 table reads and accumulations per example. CPU timing follows C30, excluding loading and including selection. No grouped execution comparison is applicable here.

BIG1 replaces the LOG1 tag. The nested packet has a uint32 JSON header length, and the header gives the core and part lengths, so the scale and trailing feature list are self-delimiting. The sparse list pays two count bytes and five bytes per pair. It is expanded at load into a zero-initialized table of 3 times alphabet size squared bytes. No RAM savings are claimed. The runner uses the known LOG1 length when slicing. Test accuracy is measured against the known source, never supplied to the router.
