# MA-975 | PA287 fixed-stack programming proxy

Run with CPU PyTorch and NumPy from a scratch copy with PYTHONPATH=source:
`python -m unittest discover -s tests`, `python source/stack.py development`, `python source/stack.py fresh`.

Two fixed 8×8 phase plates and one electronic phase plane. Each phase multiplication is followed by a unitary FFT. Four detector quadrants classify Gaussian spots with distinct output permutations. The first propagation is shared in the batched CPU implementation. Timings are per task-input after decoding. Fit time is common to all compilers. A 128-byte method header fixes shapes and decoding. Both fixed plates are charged. Native phases use float32. SVD uses float16 mean, factors and codes. Four-bit settings pack two per byte. No plates move. Changed pixels use wrapped differences above .01 radians. These counts cannot determine switching energy.
