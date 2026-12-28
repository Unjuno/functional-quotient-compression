# MA-1110 | Causal KV provenance

Use NumPy on CPU in this directory.

```bash
export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
python source/cache.py development
python source/cache.py fresh
python -m unittest discover -s tests
```

Two attention-only residual blocks with no normalization or positional encoding. All four agents receive identical token IDs and embedding weights. For row query q, applying K(I+ABᵀ) is equivalent to querying K with q(I+BAᵀ). Apply the value transform after the weighted sum. This identity requires the same underlying hidden states. Inspired by MA-691 and PA156. Latent stores KA and VC for each agent and neutral layer, a CPU analogue of a component of PA364 and PA365. It omits corrections to the hidden trajectory.

Build time includes prefix attention, including redundant neutral computation in hybrid. Forward timing excludes build and loading. MACs cover projection, attention, low-rank corrections and output head per token. Payload includes model archive, token IDs, method and physical cache arrays. The wrong-prefix control deliberately violates provenance. No GPU kernels, VRAM or language quality benchmark.
