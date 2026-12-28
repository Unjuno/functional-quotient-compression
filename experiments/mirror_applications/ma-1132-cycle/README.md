# MA-1132 | Paired camera screen

Run with CPU PyTorch, NumPy, tifffile and curl in this directory. The fetcher uses byte ranges on the official [ParamISP example archive](https://github.com/woo525/ParamISP), checks ZIP CRC and parses metadata opcodes without unpickling objects. Verify input hashes against the committed runs/*hash.json files in a clean checkout. Data excluded.

```bash
mkdir -p data
export PYTHONPATH=source
python source/fetch.py development
python source/cycle.py development
python -m unittest discover -s tests
python source/fetch.py fresh
python source/cycle.py fresh
git diff -- runs/*hash.json
```

Data selection always includes D90, D40 and D7000. Preprocessing uses Bayer cell RGB averages corrected by black and white levels then area pooling to 32 square. Training and evaluation split sorted captures within each device. ISO and shutter are log2 scaled. EXIF is two float32 values and device ID one byte per pair. The signed code changes sign on inversion. The cycle loss comparison uses twice as many training forwards. Per-image time covers paired forward and inverse predictions on a single CPU thread, excluding preprocessing and cycle diagnostics. CIE76 uses D65. The stress operator doubles the predicted sRGB, saturates, quantizes and rescales. See collision tests.
