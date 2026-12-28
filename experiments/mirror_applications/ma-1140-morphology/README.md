# MA-1140 | Joint topology and dynamics shift

CPU NumPy. Run here

```bash
export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
python source/graph.py development
python -m unittest discover -s tests
python source/graph.py fresh
python source/analytic.py
```

The operator uses a negative graph Laplacian. Each body supplies 64 noisy calibration samples with observed states, accelerations and commands. Linear least squares estimates five coefficients per node. PCA projects these estimates onto a source basis. Embed regresses the coefficients from estimated self-position and action coefficients. The physical diagnostic substitutes a fixed known span in the same two-component decoder, billing both vectors. Its serialized mode tag denotes the identical PCA2 decoder layout.

One 128-byte header plus two seven-byte parent arrays and all float32 tensors. Rollouts use float64 arithmetic with 128 bytes of dynamic state per body. Time excludes initial calibration and includes batched propagation. Energy error is relative to the matched unforced reference with physical damping. It is not deviation from constant energy.
