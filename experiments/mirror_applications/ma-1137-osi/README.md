# MA-1137 | Estimated dynamics

CPU PyTorch. From this directory run

```bash
export PYTHONPATH=source
python source/osi.py development
python -m unittest discover -s tests
python source/osi.py fresh
```

The velocity and yaw channels have independent mass and inertia with shared friction. A bounded force and torque teacher supplies supervised targets. Current rates, commanded rates and normalized physical estimates enter a universal actor. The observer sees current rates and eight increments and action pairs. Only diagnostic oracle rows substitute true parameters, retaining the same payload. Constant uses the centered mean without an observer. No policy updates occur online.

The learned dense physics map is compressed after training by truncated SVD or magnitude pruning. Sparse indices cost one byte each and are expanded before timing. The 256-byte header specifies the method and tensor layout. History is writable state separate from persistent bytes. Linear MACs exclude activations. Policy time is batched CPU time per world. Recovery starts at the first qualifying window and is capped at four seconds. Model mismatch reports absolute error in simulator units.
