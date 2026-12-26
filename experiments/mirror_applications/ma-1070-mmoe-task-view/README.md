# MA-1070 · Task views inside MMoE

**Mirror insertion:** this experiment adds a task-specific code `m` to the pre-ReLU affine outputs of shared MMoE experts so that their activation regions can differ by objective without duplicating the expert banks.

**H** A small learned rotation should improve both next-period targets by at least 0.002 AUC against the best shared control while meeting the predeclared logloss, private-model gap, storage and throughput limits. The complete conditions are in [PROTOCOL.json](PROTOCOL.json).

**T** The standard KuaiRand-1K logs provide two separately observed behaviors. The model has six experts, two softmax gates and two towers. The nearest controls are [native MMoE](https://research.google/pubs/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-of-experts/) and an equally sized paired gain. Also compare uniform sharing, FiLM, multiplicative [BatchEnsemble-style](https://arxiv.org/abs/2002.06715) factors and two full models. Compare interference with the independent reference and intervene on the trained task code.

**D** FAIL at the locked budget. See the [report](RESULTS.md), [status](STATUS.md) and [verification](VERIFICATION.json).

**C** Small per-task gains or ordinary gating might already explain the full benefit. Native MMoE already stores one expert bank. The incremental code removes no native weights.

**U** One logged time split cannot establish online uplift, general capacity, or production throughput. The click field combines valid play with clicks across UI types.

## Data and provenance

The [original feasibility pass](initial_feasibility/STATUS.md) found no suitable source among the Criteo links. AM-01 reopens this question with a different dataset before any model scores. [KuaiRand](https://kuairand.com/), Gao et al., CIKM 2022, [doi:10.1145/3511808.3557624](https://doi.org/10.1145/3511808.3557624), CC BY-SA 4.0. We use the two standard display logs from a [pinned public mirror](https://huggingface.co/datasets/numberbeat6/kuairand/tree/b86438794b71ac3ebb95d96e167f52d22edccda7). The original Zenodo endpoint returned HTTP 403 in this container. Integrity checks use the mirror's exact Git LFS hashes. Source data and learned user tables stay outside Git.

## Reproduction

Use Python 3.12 with the library versions in [FRESH_FREEZE.json](FRESH_FREEZE.json) and SciPy for the independent rank check. Run in this directory. The first command below runs the model and diagnostic tests. The second reconstructs the missing external files from the recorded seeds, checking the hashes from the audit. The replay checks every logit and independently recalculates ROC AUC, AP and logloss. Rebuild and timing can vary by platform. A hash mismatch is a failed replay.

```sh
python -B -m unittest discover -s tests -v
python -B source/rebuild.py
python -B source/verify.py
python -B source/report.py
python -B source/diagnostics.py
python -B source/fold.py
python -B source/private.py
python -B source/check_supplement.py
```

The last four scripts are [post hoc diagnostics](DIAGNOSTICS.md), including a [development-only private-state decomposition](PRIVATE_DIAGNOSTIC.md). Run in a scratch checkout to avoid replacing the recorded timings. The supplemental check validates the regenerated diagnostic files.

The original run order was `source/run.py dev`, commit the development results and code, `source/run.py freeze`, commit the freeze, then `source/run.py audit`. These commands are for a new run and reject an existing freeze or audit as appropriate. The checked run has its own immutable protocol and selection. Use rebuild for replay. Raw logs default to `/tmp/ma-kuairand-1k` and artifacts to `/tmp/ma1070-artifacts`. The Git records contain aggregate results and content hashes only.

## Accounting

The inference binary is a length prefix, a canonical JSON decoder description and directly loadable little-endian FP32 arrays. There are no per-ID maps beyond the embedding rows. The five fields have a fully specified fixed transformation. The application supplies user and video IDs, tab, hour and video duration. Counts include gates, towers and task-dependent parameters. MACs are per display for both logits. View arithmetic is separate. QPS measures in-memory CPU inference on already encoded inputs. All methods receive the same inputs. Single-thread timings exclude queueing, network and logging.

The independent control is two uncoupled predictors with separate embeddings, experts, gates and heads. The native comparator shares embeddings and experts. A private gain can reflect either source of sharing or the learning budget. Paired-gain and Mirror variants start with identical native predictions. The latter changes each expert's affine rows before the ReLU, which can alter the set of active channels even at the same routing probabilities.
