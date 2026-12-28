# MA-987 | PA288 and PA289 structured unitary controls

Use NumPy and PYTHONPATH=source in a scratch checkout:
`python -m unittest discover -s tests`, `python source/beam.py development`, `python source/beam.py fresh`.
Each state has an ideal unitary channel equal to the adjoint of the target precoder. All streams carry QPSK. EVM compares recovered symbols to transmitted symbols without equalization. Gain averages squared diagonal magnitudes. The guard test measures power in inactive digital bins after an IFFT/FFT round trip. This test cannot validate a continuous spectral mask or transmitter hardware.

A 128-byte header specifies layout. A fixed DFT is analytic. Phase banks require eight programmable complex phase rotations after the DFT, with 8-bit settings or computed angles from the grid or 12-bit steering word. Flat uses 64 complex weights. CPU timing uses dense 64-complex-MAC application for every method plus amortized bank decoding. The channel and mask checks are excluded.
