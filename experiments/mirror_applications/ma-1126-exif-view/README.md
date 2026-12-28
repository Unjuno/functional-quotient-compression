# MA-1126 | EXIF residual screen

Run with CPU PyTorch, NumPy, tifffile and curl in this directory. The fetcher uses byte ranges on the official [ParamISP example archive](https://github.com/woo525/ParamISP), checks ZIP CRC and parses metadata opcodes without unpickling objects. Verify input hashes against the committed runs/*hash.json files in a clean checkout. Data excluded.

```bash
mkdir -p data
export PYTHONPATH=source
python source/fetch.py development
python source/isp.py development
python -m unittest discover -s tests
python source/fetch.py fresh
python source/isp.py fresh
git diff -- runs/*hash.json
```

Use a separate data directory. Development holds D40 out of RAISE. Fresh trains on all RAISE. S7 test uses unique timestamps at ISO64 and exposures absent from RAISE. MA-1127 used different regions of the same captures. Subtract raw black level, normalize by white minus black, average Bayer cell channels and pool both sides to 32 square. Score both directions with shared weights. Report global per-channel SSIM and mean image PSNR. Batched CPU timing excludes preprocessing. Linear MAC estimates exclude nonlinearities. Charge two float32 values per query in addition to the model. Disable only residual angles for the ablation.
