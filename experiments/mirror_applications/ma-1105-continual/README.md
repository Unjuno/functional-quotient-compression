# MA-1105 | Online subspace compression

Use the MA-1098 PyTorch and scikit-learn environment.

```bash
export PYTHONPATH=source:../ma-1098-base-spectrum/source OPENBLAS_NUM_THREADS=1
python source/online.py development
python source/online.py fresh
python -m unittest discover -s tests
```

UCI optical recognition of handwritten digits. Parity MLP then one rank-four adapter per arrival, 100 full-batch Adam steps at .01 per stage, 1257 training images. Ten one-vs-rest tasks in seeded order use the same training images. Each task introduces new labels. This is online compression after fitting, with shared training inputs across tasks. No old training logits or original factors are supplied to the shared update. All methods see the same incoming adapter.

Inspired by PA361 and PA362. The left basis tracks leading eigenvectors of accumulated update covariance. Fixed keeps the first basis. Drift retains coordinates as the basis rotates. Shared recalculates them. Private adds rank-one or rank-two residuals. Independent truncated SVD controls always use the incoming adapter. No test task ID, every seen classifier scores all 540 held images. Future NLL is a common unadapted baseline. Flips compare signs on old roles to their arrival predictions.

A forward costs 8256 linear MACs per role and image in isolation, with the first layer shared. CPU warm time averages five calls over all seen tasks. Build covers covariance and basis. Rewrite includes compression and full serialization, excluding disk. Sum bytes across steps for total serialized volume. Persistent writable covariance excludes temporary scratch and is additional to the inference file.
