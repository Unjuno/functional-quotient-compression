# MA-1148 | Angular and channel grid

CPU NumPy and scipy. [OpenSLR 28](https://www.openslr.org/28/), real RWCP impulse responses, Apache 2.0 per distribution. No audio redistributed. Use curl with byte range support.

```bash
mkdir -p data
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=source
python source/fetch.py e2a ofc
python source/grid.py development
python -m unittest discover -s tests
python source/fetch.py e2b jr2
sha256sum -c sources.sha256
python source/grid.py fresh
```

The last two commands checking hashes and evaluating can run in either order. Use the first eight channels and one normalized 8192-sample response per grid cell. Source directions and channels are categorical. Each room stores an intercept, source offsets, receiver offsets and phase from one training cell. The spectral ablation omits block energy. Ridge uses normalized grid indices and their second-order terms. Rank four shares a basis across both rooms. Nearest uses the same channel at the closest measured angle. Charge one 256-byte header plus both room states and any shared basis. Per-room rows repeat the combined deployment size and build time. Metrics follow MA-1147.
