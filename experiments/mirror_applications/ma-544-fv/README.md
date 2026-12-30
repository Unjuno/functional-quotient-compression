# MA-544

CPU PyTorch and NumPy. Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy.

Eight random permutations train the shared executor on 128 transitions. Freeze it and reuse each task embedding for four variants via task ID modulo eight. Cycle two or six outputs per variant. Train on all 512 single steps. Evaluate 16,384 unseen two-step compositions with discrete feedback. Rare means either true transition uses an exception. All methods use the same evaluation inputs.

Mirror adds two learned coefficients per exception times a learned 2 by 24 basis. Dense uses 24 values per exception. Private initializes an independent embedding per variant from the parent and always uses it. Patch stores exact exception outputs and otherwise executes the shared model. Lookup stores all outputs directly. Index positions are supplied at training and paid at deployment. No detection claim. All neural methods retain the complete frozen base including its eight original embeddings. Private could prune those unused embeddings, saving 768 B. Timing includes index matching and both steps, excluding deserialization. MACs count linear and attention matrix products only.
