# MA-1070 · Task views inside MMoE

**Mirror insertion:** this experiment adds a task-specific code `m` to the pre-ReLU affine outputs of shared MMoE experts so that their activation regions can differ by objective without duplicating the expert banks.

**H** A small learned rotation should improve both next-period targets by at least 0.002 AUC against the best shared control while meeting the predeclared logloss, private-model gap, storage and throughput limits. The complete conditions are in [PROTOCOL.json](PROTOCOL.json).

**T** The standard KuaiRand-1K logs provide two separately observed behaviors. The model has six experts, two softmax gates and two towers. The nearest controls are [native MMoE](https://research.google/pubs/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-of-experts/) and an equally sized paired gain. Also compare uniform sharing, FiLM, multiplicative [BatchEnsemble-style](https://arxiv.org/abs/2002.06715) factors and two full models. Compare interference with the independent reference and intervene on the trained task code.

**D** See [STATUS.md](STATUS.md) for the current evidence stage.

**C** Small per-task gains or ordinary gating might already explain the full benefit. Native MMoE already stores one expert bank. The incremental code removes no native weights.

**U** One logged time split cannot establish online uplift, general capacity, or production throughput. The click field combines valid play with clicks across UI types.

## Data and provenance

The [original feasibility pass](initial_feasibility/STATUS.md) found no suitable source among the Criteo links. AM-01 reopens this question with a different dataset before any model scores. [KuaiRand](https://kuairand.com/), Gao et al., CIKM 2022, [doi:10.1145/3511808.3557624](https://doi.org/10.1145/3511808.3557624), CC BY-SA 4.0. We use the two standard display logs from a [pinned public mirror](https://huggingface.co/datasets/numberbeat6/kuairand/tree/b86438794b71ac3ebb95d96e167f52d22edccda7). The original Zenodo endpoint returned HTTP 403 in this container. Integrity checks use the mirror's exact Git LFS hashes. Source data and learned user tables stay outside Git.
