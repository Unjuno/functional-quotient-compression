# MA-1112 | Switch provenance

Run with CPU NumPy.

```bash
export PYTHONPATH=source:../ma-1111-neutral-cache/source:../ma-1110-kv-provenance/source OPENBLAS_NUM_THREADS=1
python source/alias.py development
python source/alias.py fresh
python -m unittest discover -s tests
```

MA-1110 two-block synthetic decoder and MA-1111 replay. Four handles reference one or four first-layer KV buffers. Each hybrid agent retains its own second-layer KV. Unique addresses are counted after uncompressed NPZ reload. Serialized cache includes IDs, mapping and method. Model adds 99276 bytes. Explicit duplicate bytes count avoidable first-layer fork copies only. Both hybrids also copy four private second-layer slices, 2048 bytes per token total. Numerical scratch and serialization copies are excluded from resident array size.

Fixed one-byte token IDs parsed and validated once. SHA-256 records the common stream. Late activation uses neutral K/V through both prefix layers and applies the selected adapter only to the probe. It has a different reference semantics. Controls inspired by PA154, PA155, PA364 and PA365. MACs include per-request recomputation. Cold build, parsing, handle construction and first probe are separate. No device allocator, model training or disk IO benchmark.
