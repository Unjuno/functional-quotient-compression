# MA-978 | PA295 and PA286 calibrated phase precision

Run with NumPy and PYTHONPATH=source in a scratch checkout using
`python -m unittest discover -s tests`, `python source/bits.py development`, `python source/bits.py fresh`.

All programs include 128 bytes selecting controller layout and 256 bytes of measured-in-model float32 calibration offsets. Arithmetic decoding needs no lookup table. Direct uses a circular grid. Both residual methods store 64 float32 circular means. Affine adds 64 ranges and Mirror one global range. Codes pack exactly 2048 times k bits. The device subtracts calibration before rounding to the 12-bit DAC and the simulator adds true bias. CPU time includes decode and 28-cell synthesis per map. Ideal error determines the locked gate. Loss sensitivity assumes .1 dB per cell.
