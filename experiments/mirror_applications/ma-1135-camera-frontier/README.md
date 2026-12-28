# MA-1135 | Camera frontier screen

Run with CPU PyTorch, NumPy, tifffile and curl in this directory. The fetcher uses byte ranges on the official [ParamISP example archive](https://github.com/woo525/ParamISP), checks ZIP CRC and parses metadata opcodes without unpickling objects. Verify input hashes against the committed runs/*hash.json files in a clean checkout. Data excluded.

```bash
mkdir -p data
export PYTHONPATH=source
python source/fetch.py development
python source/front.py development
python -m unittest discover -s tests
python source/fetch.py fresh
python source/front.py fresh
git diff -- runs/*hash.json
```

Run python source/pareto.py after fresh. The two Pareto sets minimize average CIE76 and persistent bytes and maximize mean PSNR, with optional minimization of mean CPU time. The private baseline covers one phone only. Benchmarks use 32 square pooled Bayer to RGB pairs. Timing includes feature generation and rendering after pooling, median of five batches of ten runs. Width 16, hidden tanh and output sigmoid. For device adaptation only the new row changes. Tile repeats a two-value device code eight times. Local uses the 8 square tile mean. All models include preprocessing metadata. Inputs use one byte for device and optionally eight for ISO and shutter.
Run python source/diagnose.py for the post hoc frozen basis comparison.
