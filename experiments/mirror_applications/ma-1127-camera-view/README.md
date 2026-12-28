# MA-1127 | Camera adaptation screen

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

One paired crop per capture, 512 square. Bayer cells reduced to RGB using both greens and divided by metadata white level. Area average both sides to 32 square. Each direction uses the same 4→16→3 network with a direction input. Shared models train on source images only. Adaptation fits the held camera row with trunk frozen. Private fits one standalone model on the four enrollment images only. The private payload covers only the target. All shared codes are paid. Timing averages 50 batched forwards per test set and excludes preprocessing. MACs count linear layers only. SSIM uses per-channel image-wide moments.
