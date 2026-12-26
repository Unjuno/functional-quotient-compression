# MA-1073 · Sharing user and movie codebooks

**H · Hypothesis.** A shared pair of quotient and remainder embedding tables can serve both high-cardinality fields. At the same bytes, user and movie rotations should add at least .005 AUC above the strongest compact alternatives while preserving field use, quality and throughput. [Frozen design](PROTOCOL.json).

**T · Design.** Use two separate temporal MovieLens 32M samples with two development and three fresh initializations each. Each panel uses two fields and generalized matrix factorization (GMF) for a binary rating target. The common table generates two role vectors. A field-specific angle transforms each adjacent pair before the elementwise product. The only incremental rotation weights are two arrays of eight angles. Distinguish address collisions, table sharing, private quotient allocation and readout parameterization. Question one is whether physical sharing works. Question two is whether rotation specifically helps.

**D · Decision.** See [STATUS.md](STATUS.md).

**C · Simpler explanation.** For each pair, the output term is `uᵀ Rᵤᵀ diag(h) Rᵢ i`. This is a bilinear form `uᵀ B i` with four learned scalars either way. The converse follows by a two-dimensional singular value decomposition, absorbing reflections into signs of the diagonal. This applies to the computational cut after field embeddings and unknown fallback. It does not require rebuilding either codebook. A diagonal gain can likewise be absorbed into the GMF coefficients. An advantage at a finite budget may arise from the learning trajectory. A folding audit separately checks the storage and numerical predictions of an already fitted predictor.

**U · Limitations.** These are observed ratings, two temporal panels of one service, CPU execution and finite budgets. There are no independent labels for the two fields. A change under field ablation measures model reliance on that field. No inference to production clicks, optimized GPU TT-Rec or capacity.

## Prior work

- [PA339, complementary partitions](https://arxiv.org/abs/1909.02107) gives distinct pairs of small table addresses. We include additive and multiplicative independent partitions. A shared namespace can remove physical rows but can also make unrelated fields access identical vectors.
- [PA340, TT-Rec](https://arxiv.org/abs/2101.11714) compresses an embedding table with tensor trains. The TT controls contract three selected cores. Caching and fused GPU kernels are outside this test.
- [PA338, DHE](https://arxiv.org/abs/2010.10784) generates embedding vectors from deterministic hash features. Unknown IDs receive their field mean under the same rule as the table models. Both sorted key lists are charged.

## Data and provenance

[GroupLens MovieLens 32M](https://grouplens.org/datasets/movielens/32m/), Harper and Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS (2015), [DOI](https://doi.org/10.1145/2827872). Use subject to the [research conditions](https://files.grouplens.org/datasets/movielens/ml-32m-README.html), including redistribution and commercial restrictions. Raw samples and trained files stay outside Git. The panels use disjoint calendar intervals and disjoint user groups from [MA-1072](../ma-1072-zipf-private-frontier/README.md), which supplies the native model implementations. Movie support can overlap.

[The older ML-1M pilot](initial_feasibility/STATUS.md) is preserved, with line endings normalized, alongside the earlier protocol and results. [AM-01](AMENDMENTS.md) explains the differences. No earlier score is treated as fresh.


## Reproduce AM-01

Use Linux x86-64, Python 3.12, PyTorch 2.6.0 CPU, NumPy 2.2.6 and SciPy 1.18.1. Keep this directory together with the sibling MA-1072 native sources. The audit hashes are specific to the pinned versions and device, and wall-clock measurements are not expected to repeat exactly. Set `ML32_ARCHIVE` to the external source ZIP and `MA1073_CACHE` to an external writable private directory to override defaults. If the ZIP is absent, the download routine acquires the hash-pinned research dataset from GroupLens. No ratings or predictor files belong in Git. These commands from the experiment directory validate the recorded comparison in a full checkout. Do not enable Python assertion stripping.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest discover -s tests -v
python -B source/rebuild.py
python -B source/field_report.py --check
python -B source/verify.py
```

[Development](runs/development.json) was collected by preparing the two early periods with `python -B source/panels.py`, then running `python -B source/study.py development E 107320` and the other combinations of E/F and 107320/107321 in separate processes. `combine` selected the epochs and rotation with the registered rule. A commit of those development results preceded `freeze`. Commit [162c97e4](https://github.com/Unjuno/functional-quotient-compression/commit/162c97e408adfe9e7178b08277cb3596560d0998) recorded the [freeze](FREEZE.json) before `python -B source/study.py audit`. Audit timing used one process and a single CPU thread. The original driver intentionally refuses to overwrite evidence. `source/rebuild.py` works from the recorded freeze, recomputes each model and checks the original lengths and hashes. `--panel E --seed 107330` limits it to one block. `source/verify.py` expects all six rebuilt blocks. It also checks one record per method and block, independent field ablations, paired gates and user-level bootstrap reductions.

[Core table](RESULTS_CORE.csv) contains each method per seed, each folded deployment, and all subsets. For a fold, the wall-time column is the one-time conversion cost and additional updates and training rows are zero. For the item rate, it is the estimation cost and there are zero gradient updates. For fitted models it is training time including initialization and mean recomputation. The active compute column is a MAC proxy per row. The operations outside it are listed alongside. Each latency covers a 512-row batch. See [seed means](runs/summary.csv), [frontiers](runs/frontiers.json) and [AM-02](packaging/README.md) for the deployment sensitivity analysis.
