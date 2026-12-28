# MA-1136 | Causal adaptation

Run with CPU PyTorch.

```bash
export PYTHONPATH=source
python source/cart.py development
python -m unittest discover -s tests
python source/cart.py fresh
```

A cart experiences smoothed dry friction and sinusoidal force disturbance. Least squares fits the frozen force policy from 1000 synthetic cases. A history MLP predicts the two rotated training coordinates, physical offsets, feature gains, one fixed axis or a learned line. The residual adds an independent two-output head. Bank predicts the source condition class and selects a stored fitted linear expert. These are mechanism analogues. The constant uses the mean feedback. No trainable component observes physics at evaluation. The velocity reference is a public command.

Each policy receives current speed and eight increment/action pairs. Window is 64 writable bytes, with current speed and command provided separately. Policy time includes input packing on CPU, divided by batch size 96. Adapter FLOPs count linear multiply-adds only. All payloads include the same complete fitted actor with a 128-byte header and float32 state. Recovery reports first qualifying window start, in seconds relative to the first post-change observation, capped at four seconds.
