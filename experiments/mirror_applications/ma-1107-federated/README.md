# MA-1107 | One-round consensus

Use the MA-1098 PyTorch and scikit-learn environment.

```bash
export PYTHONPATH=source:../ma-1098-base-spectrum/source OPENBLAS_NUM_THREADS=1
python source/federated.py development
python source/federated.py fresh
python -m unittest discover -s tests
```

UCI optical recognition of handwritten digits, 1257 training and 540 test images. A central parity MLP is provisioned before partitioning. Six disjoint local training sets and six disjoint test sets per seed. Each local adapter targets digit below five with 100 full batch Adam steps at .01. Equal client weight. Independent upload and singular-value truncation of mean delta implement a rank-compatible baseline. Projector consensus inspired by PA358 and PA359. Factor bases come from products with their native ranks. Pair left and right consensus directions by the projected mean SVD. The diagonal projection with a private rank-one residual is View. Private alone uses rank-one SVD of the native update.

One server bank file includes the base once. Each client file includes the base. Traffic excludes provisioned base. Full unicast return counts redundant dictionary copies. Local training alone could skip both transfers. No security, privacy or decentralized pretraining claim. CPU warm time sums per-client 30-call means across 540 total examples. Each example uses 8256 linear MACs. Aggregation time covers all codecs together.
