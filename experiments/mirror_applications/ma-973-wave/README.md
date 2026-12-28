# MA-973 | PA286 and PA295 wavelength configuration study

Run in a scratch checkout with NumPy and PYTHONPATH=source via
`python -m unittest discover -s tests`, `python source/spectral.py development`, `python source/spectral.py fresh`.
The MA-972 periodic mesh accepts per-channel loss here. Each task has 64 phase intercepts. Linear adds 64 slopes per task, Mirror shares 64 slopes and rank1 adds a truncated interaction. All are directly fitted from full settings. The header occupies 128 bytes. Signed slopes and factors use a pi offset. Each 12-bit code occupies two stored bytes. The byte baseline uses 8 bits.

CPU time includes decoding and 28 cells per map plus mixing, amortized over 128 maps. Relative Frobenius errors compare to ideal unquantized transfer. Isolated effects include configuration error. Leakage is an assumed coherent field admixture at readout, without edge wrap. This sensitivity model cannot establish physical wavelength isolation or simultaneous realizability.
