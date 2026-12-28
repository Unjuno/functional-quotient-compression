# MA-1128 | Directed phone color transfer

[camvcam](https://github.com/devon-n/camvcam/tree/1cc522bd2b344e4b75e716a182bedeeb56c15278) publishes a sharpness-filtered subset of 60 same-scene JPEG pairs credited to Li et al., Uni-ISP / FiveCam (MIT per publisher). No images redistributed. This is a coarse color consistency task. No RAW reconstruction or calibrated chart comparisons.

Run with Python, Pillow, NumPy, CPU torch and curl.

```bash
mkdir -p data
export PYTHONPATH=source
python source/fetch.py development
python source/style.py development
python -m unittest discover -s tests
python source/fetch.py fresh
sha256sum -c sources.sha256
python source/style.py fresh
```

Source 0 denotes iPhone 14 Pro Max, source 1 Pixel 6 Pro. Each fit trains the opposite transfer direction and two identity tasks. Offset negates the reverse mean RGB change. Scene conditioning is the global RGB mean. RGB PSNR and CIE76 use 8×8 area-pooled JPEGs. Timing excludes loading, pooling and scene mean. Linear MAC proxy excludes nonlinearities. Serial format uses a 128-byte header with fixed mode-specific float32 weights.
