# MA-955 | PA279 stochastic sharing mechanism

One linear C8 layer on 16 synthetic tasks. Each map transforms a length-eight input into eight class scores. Training sees the teacher scores. Private Sinkhorn and Mirror apply eight row/column normalizations to exponentiated logits. Rank two uses the same number of parameters directly in matrix space. Exact cyclic convolution uses a task-specific filter. No implementation claim about the full prior-art architecture.

In a clean copy with CPU PyTorch and NumPy run
`PYTHONPATH=source python -m unittest discover -s tests`,
`python source/orbit.py development`, then `python source/orbit.py fresh`.
Times in microseconds per example include operator generation for batches of 4096. Compute columns separate dense multiply MACs, generator MACs and normalization iterations. Commutator measures relative change under simultaneous cyclic shift of rows and columns. Residual is the worst row sum, column sum or nonnegativity violation. Serialized data uses a padded 128-byte JSON header and contiguous native float32 arrays.
