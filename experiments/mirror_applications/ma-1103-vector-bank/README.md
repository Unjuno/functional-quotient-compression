# MA-1103 | Rotation after vector composition

Use the MA-1098 CPU PyTorch and scikit-learn environment.

```bash
export PYTHONPATH=source:../ma-1098-base-spectrum/source OPENBLAS_NUM_THREADS=1
python source/vector.py development
python source/vector.py fresh
python -m unittest discover -s tests
```

UCI optical recognition of handwritten digits. Per split fit a parity MLP on 1257 images then train ten independent one-vs-rest tasks jointly on the same images. Report balanced metrics on the remaining 540. Each stage uses 100 full batch Adam updates, LR .01 in float64. The VB-LoRA control implements the PA354 mechanism on the second 64 by 64 matrix. Its 32 vectors are shared across tasks and both factors. Each chunk uses softmax over its two largest logits. Training updates the bank and active coefficients. Retain only selected IDs and normalized weights. A unit-centered scalar gain or rotation on adjacent pairs follows the weighted sum. See FREEZE.md for initialization.

Warm CPU time uses all ten decoded matrices with one shared first layer. Cold parsing includes materializing all updates. A role alone uses 8256 linear MACs per example. Bank assembly adds 512 weighted scalar products and 8192 factor MACs per role. View rotates 128 pairs per role using 16 angles. Storage includes a fixed header and 67080 bytes of frozen parameters. GPU timings remain unavailable.
