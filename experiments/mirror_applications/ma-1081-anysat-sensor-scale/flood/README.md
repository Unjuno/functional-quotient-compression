# MA-1081 AM-01 · Flood mapping on unseen events

[Protocol](PROTOCOL.json) · [Parent study](../README.md) · [PA347](https://arxiv.org/abs/2412.14123)

This amendment was planned during the initial PASTIS downstream fits before the primary evaluation opened. The parent uses five classes and held downstream instruments. Here the binary response permits an exact algebraic control. The data are outside GeoPlex according to PA347. Both sensors are seen at fitting time, while test locations, events and two new pixel sizes are held out. This question and its decision remain separate from the primary experiment.

> **Mirror insertion:** this experiment adds a sensor and sampling coordinate to the dense AnySat features before one shared water logit so that conditional spatial contrast can replace a collection of private classifiers.

## Hypothesis

The multiplicative parameterization improves water mIoU at new pixel sizes and events under a fixed training budget, compared with equally sized logit-space coefficients, fixed spatial filtering and direct pointwise gains. Two scalar contrast strengths give a particularly cheap control. The parent protocol includes the physical encoder. We keep both required projectors and record the bytes of a separate deployment with the correct preprocessing metadata. We do not credit projector pruning to the view.

For channel j, sensor t, relative ratio r, α = (r−1)/2 and local contrast Lx, the original intervention is

```
w (x + α a[t] ⊙ Lx) + b = w x + b + α c[t] Lx
c[t,j] = w[j] a[t,j]
```

When every w[j] is nonzero the transformation is invertible over the reals. An unconstrained vector c can also have a nonzero component where w is zero. The direct path has as many parameters as the factorized one. It can use different arithmetic. We measure both serialized policies, training them independently. We separately fold the trained factors without a refit and check prediction drift. A quality win could result from optimization or regularization. It cannot establish new representational capacity here.

The success gate requires a .005 mIoU lead against the strongest designated simple method on **each** instrument under held ratios as well as the intervention, known-ratio retention, private, bytes, uncertainty and timing tests. Exact definitions and support cutoffs are in the protocol. Failure to gain over the equally sized direct path on either eligible instrument refutes the joint mechanism.

## Data and scope

Bonafilia, Tellman, Anderson and Issenberg, *Sen1Floods11, a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1*, CVPR Workshops 2020. [Maintainer access and citation instructions](https://github.com/cloudtostreet/Sen1Floods11), [official event metadata](https://storage.googleapis.com/sen1floods11/v1.1/Sen1Floods11_Metadata.geojson), [official catalog](https://storage.googleapis.com/sen1floods11/v1.1/catalog/catalog.json). The public STAC label and input collections specify proprietary. We use the public research access path, record identifiers and report aggregate statistics. We redistribute no imagery or source labels. The official [AnySat code](https://github.com/gastruc/AnySat/blob/5f6f475e1a22ce5e3a56a5b18f4ed6d24eca2a4a/src/data/Sen1floods11.py) motivates the radar ratio and selection of ten optical bands. This screen uses one date per instrument and fixed training statistics. Whole flood events are allocated to one split only. No performance selection of scenes, no pseudo-labeled chips and no direct comparison with the benchmark leaderboard.

## Reproduction

From this folder, with the same dependencies, CPU environment and Git history as the parent, run

```bash
export MA1081_CACHE="$HOME/.cache/ma1081"
export PYTHONPATH=source:../source
export MKL_NUM_THREADS=3 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s tests
python -B ../reporting/verify_am01.py rebuild all --rebuild
python -B ../reporting/verify_am01.py check_flood
```

Object IDs, source generations and integrity checks are pinned in [INPUTS.json](runs/INPUTS.json). The cache is outside Git. The replay uses official public object generations, checks their checksums and SHA-256 values, strict-loads the released model, rebuilds the deployment and derived features, and repeats all fitting with the selected budget. FP32 parity checks assume the stated software and CPU operations. The timing verification uses the original individual windows. Duplicate executions on other machines may have different timings.

The original first-use commands were `source/events.py index`, `source/events.py fetch`, `source/representation.py` and `source/water.py` before the write-once lock in `source/dispatch.py`. Test data follow a distinct lock. `source/check_flood.py` independently evaluates the stored binary predictions, semantic metrics, event omissions and resampling intervals, followed by full regeneration of the result and identity tables. The baseline uses native dense features with the prescribed scalar logistic readout. The paper reports a larger multimodal configuration on a different split.

[Results and verifier path correction](RESULTS.md) · [Tables](TABLES.md) · [Offline comparison](../EXPLORER.html)
