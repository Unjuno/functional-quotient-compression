# MA-1129 | Local tone screen

Run with CPU PyTorch, NumPy, tifffile and curl in this directory. The fetcher uses byte ranges on the official [ParamISP example archive](https://github.com/woo525/ParamISP), checks ZIP CRC and parses metadata opcodes without unpickling objects. Verify input hashes against the committed runs/*hash.json files in a clean checkout. Data excluded.

```bash
mkdir -p data
export PYTHONPATH=source
python source/fetch.py development
python source/local.py development
python -m unittest discover -s tests
python source/fetch.py fresh
python source/local.py fresh
git diff -- runs/*hash.json
```

Use a separate data directory. Second nearest complete 512 square paired patch, Bayer cells averaged and normalized by black and white, area pooled to 32 square. Local features are mean RGB, global mean and tile coordinates. The controller produces a color matrix and a per-channel quadratic curve. View uses a rank-two output head plus a full residual on the most brightness-deviant tile. Random control hashes global brightness into a tile. MACs include the controller linear layers and RGB matrix products. Timing is CPU per image in a batch, excluding preprocessing. Control bits use a separate packed float32 stream with one uint8 index for exception variants. The stream is transient and deterministically generated. Model size includes serialized buffers and headers.
