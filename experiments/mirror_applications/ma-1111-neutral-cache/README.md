# MA-1111 | Shared prefix reconstruction

Use NumPy from this directory.

```bash
export PYTHONPATH=source:../ma-1110-kv-provenance/source OPENBLAS_NUM_THREADS=1
python source/neutral.py development
python source/neutral.py fresh
python -m unittest discover -s tests
```

See MA-1110 for the two-layer, width-32 attention decoder. PA365 and PA364 inspire the controls. One physical first-layer KV pair across four agents. Replay reconstructs specialist hidden states from paid token IDs, first projections and factors. Full stores each difference to neutral in addition to the neutral input. Rank variants store truncated SVD factors. Apply lazy transforms at read time after rebuilding the specialist second-layer projections. Hybrid and native follow MA-1110.

Build time includes redundant work by the reference implementation. First and timed probe costs include reconstruction. MAC counts include projection and attention matmuls and residual assembly. Serialized cache includes IDs and method, excludes temporary workspace. All methods add the same 99276-byte model. No training or GPU measurements.
