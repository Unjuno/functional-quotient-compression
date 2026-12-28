# MA-1021 | PA311 and PA309 calibration proxy

Use CPU PyTorch and NumPy with PYTHONPATH=source. Run in a scratch checkout using `python -m unittest discover -s tests`, `python source/drift.py development`, `python source/drift.py fresh`.

Two input rotations and two RX/RY blocks each followed by a CNOT. Train analytically on product signs. Estimate signed coherent angle errors from noisy sine probes before independent innovation. Project current estimates onto two historical singular vectors. A fixed cosine pair and individual, global and full precompensated tables provide controls. The matched arm spends all historical and current shots on current calibration. Every arm uses 256 simulated shots per prediction. Infidelity averages two thirds times squared sine of the half residual angle. CPU time covers vectorized state evolution per input. A 128-byte header selects the deterministic circuit and float32 decoder.
