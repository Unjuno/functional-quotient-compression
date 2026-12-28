# MA-1147 | Measured response retrieval

Use NumPy, scipy and curl. [OpenSLR 28](https://www.openslr.org/28/), RWCP real impulse responses, Apache 2.0 per distribution. No audio redistributed. Fetcher reads archive byte ranges and verifies CRC. Use an empty data directory.

```bash
mkdir -p data
export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
python source/fetch.py ane e1b e1c e2a
python source/room.py development
python -m unittest discover -s tests
python source/fetch.py ofc
sha256sum -c sources.sha256
python source/room.py fresh
python source/audit.py
```

Query is a uint16 azimuth. Responses are unit energy at 16 kHz on channel one. Short recordings zero padded. LSD is RMS log magnitude error with floor 1e-5. RT60 proxy triples the interval from -5 to -25 dB on the backward energy curve, capped by available samples. DRR uses ±2.5 ms around the peak. C50 includes energy up to 50 ms after the peak. Decay error covers 200 ms floored at -60 dB. Phase coherence is mean cosine. Timing includes spectral synthesis after loading. Gain uses the same FFT path for comparison.
