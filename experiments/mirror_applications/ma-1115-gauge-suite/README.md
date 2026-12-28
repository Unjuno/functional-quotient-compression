# MA-1115 | Numerical gauge falsification

Use CPU NumPy from this folder.

```bash
export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
python source/gauges.py development
python source/gauges.py fresh
python source/stress.py
python -m unittest discover -s tests
```

See PROTOCOL.json and FREEZE.md. PA358–360 and PA367 motivate testing invariance to changes of rank coordinates. Each world generates eight updates with masked factors. Rank masks are applied before the gauge operation. Condition zero labels the identity. Each trial independently changes every task's factors. Native evaluates individual projector error. Joint and consensus evaluate shared projectors. Compare outputs on common Gaussian probe inputs to the same method at identity. Oracle SVD2 is a post-hoc per-task bound. No optimizer runs.

Each payload includes a 256-byte header. Cold time decodes matrices. Warm time averages ten calls on 64 probes across all tasks. MACs per probe include eight dense multiplies. The separate post-hoc precision diagnostic repeats the generator and compares single, promoted and double multiplication with two singular value tolerances. It measures product error relative to the original untransformed double product.
