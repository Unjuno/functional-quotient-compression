# MA-1101 | Task retrieval and composition

Use the PyTorch and scikit-learn environment from MA-1098.

```bash
export PYTHONPATH=source:../ma-1098-base-spectrum/source OPENBLAS_NUM_THREADS=1
python source/merge.py development
python source/merge.py fresh
python -m unittest discover -s tests
```

UCI optical recognition of handwritten digits. A parity MLP trained on 1257 images, ten independent one-vs-rest rank-two updates to the second matrix, then 540 disjoint test images per seed. Balanced BCE, full batch Adam with LR .01 for 100 updates each stage. Every bank uses the same trained factors. PA352 motivates joint projection and PA357 the shared output investigation. CtM analogues learn no merge weights. They project into joint singular bases and average five codes. View stores diagonal coefficients in paired directions. See FREEZE.md.

Retrieval scores ten separate decisions with known IDs. Merge evaluates membership in digits 0 through 4 without an ID. Each merged artifact stands alone. Any fixed merge can also fold into a base-sized file. The stored factor codecs retain the original base for reuse. Each forward costs 8256 linear MACs per image per task in isolation. Joint inference shares its first 4096 MACs. Warm timing covers a full test set and all requested outputs. Build covers basis and code extraction, excludes final averaging. Cold time covers parsing and matrix assembly. No optimizer state at inference.
