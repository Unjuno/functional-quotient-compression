# MA-1072 · Where do private item bytes help?

**H · Hypothesis.** At a limited byte budget, allocate private state from training-time evidence of future value. An ID-specific rotation of DHE embeddings must beat matched gain, additive, replacement and popularity controls on later tail ratings while preserving the head, total quality and throughput.

**Mirror insertion.** Apply eight adjacent rotations to a frozen 16-dimensional item vector before generalized matrix factorization. The user embedding and prediction head stay fixed. An optional translation tests the limit of per-item private state. The lookup stores an int32 key and the actual code per selected item. The [protocol](PROTOCOL.json) covers the selection rule and six allocations at each of three budgets. One primary choice will be locked before audit.

**T · Design.** Use two user- and time-separated panels from GroupLens [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/). Harper and Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS (2015), [doi:10.1145/2827872](https://doi.org/10.1145/2827872). [Research terms](https://files.grouplens.org/datasets/movielens/ml-32m-README.html) apply, including restrictions on commercial use. No endorsement is implied. Study only observed ratings. Raw records, weights, ID maps and predictions stay outside version control.

**D · Decision.** See [STATUS.md](STATUS.md).

**C · Alternative.** An item bias or private embedding may recover the same gain. For fixed base vector v and item angles R, any Rv + b equals v + (Rv + b − v). With an unrestricted 16-vector residual the angles cannot extend the representable set. Pure rotations trade dimensionality against a norm and pair-energy constraint. The allocation rule and learning dynamics may still matter.

**U · Scope.** A CPU study cannot measure optimized GPU TT-Rec throughput. The panels share a service and possibly movie identities. Label imbalance, chronology, few observations per tail item and missing users constrain inference. No capacity claim.

## Prior art and deviations

- [PA338, DHE](https://arxiv.org/abs/2010.10784) already replaces lookup tables with a shared decoder. We charge hash coefficients and run that decoder for every query.
- [PA339, QR](https://arxiv.org/abs/1909.02107) already gives compact codes via complementary partitions. Both addition and product receive independent learned quotient and remainder tables.
- [PA340, TT-Rec](https://arxiv.org/abs/2101.11714) supplies a strong tensorized embedding control. We contract selected rows of three cores at two ranks with no data-dependent cache. No optimized GPU serving conclusion follows.

AM-02 preserves [the MovieLens 1M pilot](initial_feasibility/STATUS.md) and [its development records](initial_feasibility/runs/development.json). Its counter for excluded events was computed after filtering. It cannot establish the exclusion count. Its earlier “no audit opened” wording is too broad given exposure to aggregate tail information during feasibility. No pilot model is treated as a fresh comparison. The latest ML-1M rating timestamp is in February 2003. Every new event comes from 2014 or later. Details in [AMENDMENTS.md](AMENDMENTS.md).

## Replaying this experiment

Python 3.12, CPU PyTorch, NumPy, SciPy and scikit-learn. Use the versions in the freeze and run the following from this directory in a scratch checkout. The first script downloads the official archive if necessary, checks the archive against the pinned SHA-256, builds the authorized time windows and recreates the paid inference payloads. It checks every file hash against the sealed result. The verifier also works directly if the payloads are already in the external cache. Timing measurements in the supplement may vary.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s tests -v
python -B source/rebuild.py
python -B source/verify.py
python -B source/report.py
python -B source/bootstrap.py
python -B source/supplement.py
python -B source/unknown.py
python -B source/check_supplements.py
python -B source/explorer.py
```

The data cache defaults to `mirror-cache/ma1072` beside the checkout. `MA1072_CACHE` can override it. `ML32_ARCHIVE` can specify an existing copy of the pinned zip. Keep both outside the repo. The original sequence on a clean research branch was `source/run.py bases`, `source/run.py dev`, commit code and records, `source/run.py freeze`, commit that file, and finally `source/run.py audit`. These phases refuse to overwrite the main records. The two developmental passes first select an epoch per baseline, then compare private modifications using the chosen frozen DHE. No audit label is needed to run either pass.

## What the costs cover

Each inference payload contains a length-prefixed self-describing UTF-8 JSON header, followed by unpadded little-endian tensor data. A field using compact categorical indices must pay for the sorted raw int32 dictionary. Unknowns use a stored mean embedding for that field. A DHE query hashes raw IDs with the two paid coefficient vectors. There is no inference hash table or persistent generated-embedding cache. The deterministic ranker that selected private rows is a training step. Only the sorted selected IDs and their trained private values are needed at inference.

Rows in the main CSV charge each configuration for training its own base plus ranking, extracting the selected subset, a temporary full-training embedding pass and private optimization. The same base and preprocessing were physically reused between paired trials. Summing these standalone costs would double-count the work of the sweep. The smoothed count baseline is a single pass with zero gradient updates. MACs cover dense maps, core contractions and the GMF dot product. Hashes, lookups, view arithmetic and nonlinearities are separately identified. Direct QPS includes raw-key lookup, hashing and all private code operations under the stated CPU batch. It excludes file IO and parsing. There is no test of an optimized GPU implementation.

The bootstrap computes weighted ROC AUC with exact half-credit for ties. It resamples users of tail observations with replacement inside each panel, sharing draws across seeds and comparators. The percentile intervals condition on model fitting and omit shared-item correlation between users. Report all selected and nonselected methods. See the [pre-audit supplement](SUPPLEMENT.md), [exploratory user intervention](COLD_USER_DIAGNOSTIC.md) and [full report](RESULTS.md). The offline [interactive explorer](EXPLORER.html) uses the verified CSV aggregates only.

A [separate prospective check on C/D](confirmation/README.md) tests the simple user fallback. The primary allocation and rotation decision stays FAIL.
