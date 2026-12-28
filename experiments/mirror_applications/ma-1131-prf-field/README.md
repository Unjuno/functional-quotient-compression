# MA-1131 | Position dependent response

Use CPU NumPy and curl. Source is the [MAST TESS calibration archive](https://archive.stsci.edu/missions/tess/models/prf_fitsfiles/start_s0004/), CCD1 on cameras 1–4. The response includes detector effects. Use every ninth sample centered at FITS pixel 59. File order is increasing row then column. One-based nominal 5 by 5 grid approximated as uniform.

```bash
mkdir -p data
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=source
python source/fetch.py development
python source/field.py development
python -m unittest discover -s tests
python source/fetch.py fresh
sha256sum -c sources.sha256
python source/field.py fresh
python source/bank.py
```

The codec stores a fixed 256-byte JSON header and float32 arrays. Decode normalizes nonnegative predictions. Direct PCA has one global mean. View and constant use position-specific source means. Warm time includes kernel transform and inverse filtering after decoding. The auxiliary bank comparison repeats a paid target slot to isolate marginal serialized size. It does not simulate multiple independently calibrated cameras.
