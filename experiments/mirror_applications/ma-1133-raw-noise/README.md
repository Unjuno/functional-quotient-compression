# MA-1133 | RAW noise conditioning

Data from [SIDD-CC](https://huggingface.co/datasets/MhdMohammadi/SIDD-CC), Mohammadi et al., Why Low-Light Cameras Go Color Blind (2026), derived from Abdelhamed, Lin and Brown, A High-Quality Denoising Dataset for Smartphone Cameras (CVPR 2018). SIDD terms apply. No data redistributed. Custom resplit of training pairs only.

Run with CPU PyTorch, NumPy and curl. Cache files are partial MATLAB files containing a header and 256 central columns only. Hashes cover these ranges.

```bash
mkdir -p data
export PYTHONPATH=source
python source/fetch.py development
python source/raw.py development
python -m unittest discover -s tests
python source/fetch.py fresh
sha256sum -c sources.sha256
python source/raw.py fresh
```

Use unclipped noisy Bayer values at stride two, patch standard deviation and log2(ISO/100). Regress a residual to clipped reference. Evaluate clipped predictions. Noise-only denotes the same MLP without camera state. Dark and light residual standard deviations use reference threshold 0.1. They include prediction error and are not estimates of photon statistics. Compute proxy excludes neighborhood preparation, also excluded from batched CPU timing. The inference payload stores a fixed 256-byte header and float32 parameters. Query uses uint8 device and float32 ISO.
