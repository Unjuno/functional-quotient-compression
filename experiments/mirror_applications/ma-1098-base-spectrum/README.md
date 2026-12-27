# MA-1098 | Base spectrum at matched storage

Using PyTorch CPU and scikit-learn from this folder

```bash
export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
python source/spectrum.py development
python source/spectrum.py fresh
python -m unittest discover -s tests
```

Adapted MA-1096 training on UCI optical recognition of handwritten digits (Alpaydin and Kaynak). One parity MLP per split. Second layer updates, no bias tuning. Ten independent one-vs-rest fits vectorized. Only adapters 0 through 5 form the uncentered principal span. Evaluate task means on digits 6 through 9 against the rest. These tasks have training labels. Each split uses 1257 training and 540 test images.

The spectral core learns a dense matrix between the leading eight left and right singular vectors of the parity weight. Diagonal tuning uses all 64 pairs. Compare PA356, PA353 and PA352. The principal control stores six dense directions. Full payload includes base and ten codes. Runtime memory for decoded matrices is separate from file size.

Each stage uses 100 full batch updates. Add base_s and source_s to fit_s and extract_s. Source timing includes all ten native fits conservatively. CPU cold_s includes loading and decoding. Warm_s covers 540 images across all ten tasks with decoded deltas. Each task alone costs 8256 linear MACs per image. Joint evaluation shares the first 4096. The dense core uses 36864 matrix MACs per task at decode plus SVD or QR once per bank. See FREEZE.md.

Post-hoc replay after fresh evaluation

```bash
PYTHONPATH=source:../ma-1096-natural-lora/source python source/diagnostic.py
```

Each of six regenerated native payloads must match its original SHA-256. The diagnostic uses held task deltas only to bound matrix approximation. It never changes inference or selection.
