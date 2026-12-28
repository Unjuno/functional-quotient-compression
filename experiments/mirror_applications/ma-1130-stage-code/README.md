# MA-1130 | Editable stage compression

CPU PyTorch, NumPy, tifffile and curl. Same official [ParamISP example archive](https://github.com/woo525/ParamISP) and preprocessing as MA-1127. Data omitted. Run from here.

```bash
mkdir -p data
export PYTHONPATH=source
python source/fetch.py fresh
python source/stage.py development
python -m unittest discover -s tests
python source/stage.py fresh
git diff -- runs/*hash.json
```

The data fetch argument selects all four cameras. Development and fresh use separate within-device slices. Image order is lexical by directory. Scene timestamp duplicates on S7 are removed. Bayer cells are normalized by white level and pooled to 32 square. All variants include exposure, contrast around 0.5 and saturation about channel mean. A residual MLP and an optional camera bias precede each knob. The held knob cycles over sorted camera names. Supervision applies the desired change directly to sRGB. Report D65 CIE76 and absolute error of the RGB change relative to neutral. Warm time averages 20 batched evaluations. Linear MACs include basis expansion per call. Fixed 256-byte metadata header plus float32 weights. The three runtime values are separate.
