# MA-998 | PA297 and PA298 radial mechanism screen

In a scratch checkout with PyTorch, NumPy and PYTHONPATH=source, run
`python -m unittest discover -s tests`, `python source/radial.py development`, then `python source/radial.py fresh`.

A central species and environment index condition a two-site invariant pair energy. The Mirror arm shifts and dilates distance before Gaussian expansion. Shift drops dilation. Gain scales and shifts the predicted energy. FiLM transforms radial features. Embedding concatenates learned vectors with radial features before a tanh layer. Flat stores independent shift and dilation parameters, leaving unseen entries at initialization. This is a restricted message-function probe without a trained foundation checkpoint.

The fixed grid is reconstructed from the method and header. Timings include energy and two conservative forces per pair on batches of 768. MACs count the radial readout and exclude backward differentiation, 16 Gaussian functions and conditioning. Embedding adds 128 MACs per pair type before broadcasting. Units are synthetic. The rotation and translation test compares transformed forces.
