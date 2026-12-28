# MA-1108 | Unlabeled routing

Use the MA-1098 PyTorch and scikit-learn environment.

```bash
export PYTHONPATH=source:../ma-1098-base-spectrum/source OPENBLAS_NUM_THREADS=1
python source/route.py development
python source/route.py fresh
python -m unittest discover -s tests
```

UCI optical recognition of handwritten digits. Fit parity on the 1257 training images then split these into stratified disjoint source and query subsets for independent adapter fitting. Ten labeled one-vs-rest binary tasks on each side. Source permutation is random, with identity used only in scoring. No query updates enter dictionary construction. Train each stage for 100 full-batch Adam steps at .01 with balanced BCE. Test 540 disjoint images.

PA360 and PA359 motivate using SVD products. This tests cosine geometry of actual updates without learning a tokenizer. The scalar projection uses the full query delta offline. Source-only principal directions are stored as dense matrices. All inference codecs include the parity base. Each test role costs 8256 linear MACs per image with a shared first layer. Cold time covers parsing and decoding. Warm time covers all ten decoded roles. Gauge perturbation cost is excluded from routing. See FREEZE.md.
