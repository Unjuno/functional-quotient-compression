# Mirror / View · Evidence map

[Paired structure stress tests](paired/README.md) · [Japanese comparison viewer](paired/PAIRED.html) · 46 historical synthetic studies.
[Open the Japanese offline search](MAP.html) by downloading the HTML and opening it in a browser. Only the explicit links to GitHub need a network connection. Start with any MA ID, priority, family or keyword. The display counts each candidate once, keeps protocol variants separate and records the limits of each comparison. The underlying data remain in [the registry](../IDEA_REGISTRY.csv) and [the ledger](../CLAIM_LEDGER.csv). [Pinned references](PINS.csv), [metadata checks](CHECKS.csv) and [verification](VERIFICATION.json) are machine-readable.

## Historical reconciliation on 2026-12-26

**Scope.** The snapshot before reconciliation was `8dd30553ea1b28562a076233c0c8b2c7b988e29f`. Its ledger had 488 IDs with 494 reported variants. We inspected the matching research heads for untested and interrupted IDs. Across 799 MA-named heads, 75 untested IDs had at least one same-number branch. We found 29 branch decisions over 27 IDs missing from that ledger, plus separate feasibility work. Existing ID, hypothesis, priority and citation fields are retained. We changed only status and worker notes in the registry. This is bookkeeping and reproducibility work on previously run trials. No new evidence worlds were opened.

| Reconciliation | ID count | Reading |
|---|---:|---|
| Scoped FAIL | 25 | Includes one alternative protocol for MA-526. The interrupted GPT-2 steering attempt is still inconclusive. Both MA-533 and MA-534 have two separate development protocols. |
| PROMISING | 1 | MA-350 is a synthetic oracle rotation grid only. |
| NOT ESTABLISHED | 1 | MA-1141 had a poor teacher. The source ledger showed SCREENING, and the report and verifier identify a controller blocker. |

This brought the total to 514 ledger IDs including the unrun MA-594 disposition. Of 1,155 candidates, 436 were FAIL, 64 PROMISING, 13 NOT ESTABLISHED and 642 UNTESTED at reconciliation. Subsequent research changes the current counts. Use the [board](../STATUS_BOARD.md) or the generated viewer for the current branch. Neither a FAIL nor a PROMISING count estimates prevalence in neural architectures. Sampling, tasks and stopping criteria differ.

**References.** Older ledger text contains abbreviated commits, stale SHAs, multiple branch prefixes, noncanonical paths and occasional incomplete links. Each pin records the exact commit and blob found. The initial 494 used 385 direct revisions, 74 branch snapshots, 25 cumulative snapshots and 10 later result commits for MA-208, 296, 325, 375, 389, 405, 431, 452, 453 and 614. A resolved reference certifies that the document exists at that revision. It cannot establish the identity of an unavailable historical commit. The `branch` field is a historical hint and can contain multiple names. The viewer always links by full commit. MA-1058's report field held only a SHA and now points at its RESULTS.md. MA-416 and MA-446 had incomplete verifier links. MA-478 had an empty README, so its nonempty status is linked. MA-640's protocol uses its own earlier revision. Five result tables are under runs/.

**Quarantined data.** MA-436's protocol has a missing comma, also recorded in the ledger. See its amendment in the original tree. MA-898 has a verification file named for MA-897 and one MA-1066 feasibility branch contains the untouched MA-XXX template. Both references are limited to feasibility, with neither counted as a model result. An offline check catches any additional mismatched ID. The ML-1M pilot for MA-1073 and late-window exposure for MA-1074 cannot supply fresh confirmation. MA-945 and MA-990 retain both a reduced screen and a later blocked native implementation. Only the reduced screens are judged. MA-945's source registry accidentally stored FAIL in the prior-art field. Its report, ledger and replay support that scoped decision. The source evidence and historical reports stay unmodified.

## Why some records have different labels

The viewer offers filters for variant decisions and pre-measurement holds. Two historical records needed manual review when the archive was indexed. The [MA-546 Pythia trial](https://github.com/Unjuno/functional-quotient-compression/blob/2ced0e1b346568dc1b9f2086ef2c27607390c016/experiments/mirror_applications/ma-546-representation-symmetry/README.md) is FAIL. The [separate fixed linear block](https://github.com/Unjuno/functional-quotient-compression/blob/b799ca767ac7d1dcf4e9b0b9c2d5658bdb46a7b6/experiments/mirror_applications/ma-546-activation-view-symmetry/README.md) has a scoped NOT ESTABLISHED. Their measurements stay separate. [MA-594](https://github.com/Unjuno/functional-quotient-compression/blob/ab20b8d5267b7c721959c7b163ddd2920c11b191/experiments/mirror_applications/ma-594-hyperformer-mirror-basis/README.md) was put on hold after the MA-461 and MA-462 family diagnostic. The historical note says NOT ESTABLISHED because no measurement was taken. The registry counts it once as UNTESTED.

## What was rerun

[Historical checks](HISTORICAL_CHECKS.json) lists the exact pinned heads, test-file blobs, commands, test counts and focused replays. All 86 tests in the 29 suites passed after restoring dependencies. A test may check only the split, the code or a stored artifact. It does not imply a new fit. Time and hardware are not replay targets.

- MA-350 reproduced every byte hash and all 24 original metric rows using NumPy 2.3.5. The separate decoder in [recheck.py](recheck.py) reconstructed predictions from paid phase, coefficient or vector arrays because the original evaluator used a cached mode matrix. NumPy 2.2.6 missed the original 1e−12 tolerance by up to 4.10e−8. The 429 B phase file stored an equally spaced phase grid explicitly. A generated grid could be even smaller, so this does not show a gain over an optimal code.
- MA-352 retrained with the same settings. All 12 lengths agreed, no serialized hashes agreed, and maximum metric discrepancy was .000303 or less. Mirror/MIMO disagreement was .0000263/.0268371 vs the original .0000263/.0268720. The gap still exceeds .02. Exact reproducibility failed. No criterion was changed.
- MA-583/585/586 reproduced 8/80/8 scores and serialized lengths at the recorded precision. Some scorers evaluate pre-serialization representations. In particular MA-585 scores the double-precision reconstruction before casting and MA-586 returns a scale of higher precision than its stored scale. These are scoped failures, without certification of lossless decoding.
- MA-760 replayed 180 synthetic residual errors exactly and checked 270 payload lengths and hashes. The external UNet forward was not repeated.
- MA-945 reproduced 44 CPU rows from 22 payloads with the Xiph development clips `carphone_qcif` and `container_qcif`, checked by the source manifest. Maximum deviation was 7.79e−7 or less under the original 1e−5 criterion. No reserved clips were accessed.
- MA-1018 passed all 306 byte and SHA checks. Recreated targets agree with the independent target bank under AVX2. Twelve of 204 scores still exceeded the original 1e−10 tolerance (maximum 9.44e−10). These differences cannot bridge the .008 shortfall to the minimum improvement in the cited comparison. Exact cross-machine replay remains unresolved.
- MA-1075 replayed the per-role aggregation and chronological split test using the pinned ML-1M release. Native VQ-Rec and a new HSTU fit were not run.
- MA-1097's three public adapters and configs matched their manifest. The original analyzer reproduced 18 held-out errors and lengths exactly, with a 482,216 B independent bundle. The training-time base revision remains unverified.
- MA-1120 retrained all 30 conditions, reproducing filtered MRR, Hits@1 and file sizes exactly. SHA-256 differed for all 30 trained payloads. This comparison does not localize the differences to metadata versus tensors.

## Reproduce the checks

Use Python 3.12 and recent Git with SHA-1 object format. From this directory, the first two commands do not need remote branches, ML packages or network. The third expects a local Git database with all pinned commits, trees and referenced blobs (for example a full mirror of the repository including research branches). Verification disables lazy fetching. No working checkout or historical script is executed by the metadata checker.

```sh
python -B build.py --check
python -B -m unittest discover -s tests -v
python -B verify.py --git-dir /path/to/local/mirror.git
```

For historical replay, export each pinned experiment directory into a separate scratch tree preserving its repository-relative path. Run the command in HISTORICAL_CHECKS.json at the scratch root, one variant at a time. The suites used Python 3.12.14, CPU PyTorch 2.6.0, NumPy 2.2.6, pytest 9.2.0 with external plugin autoload disabled, safetensors 0.8.0, Gymnasium 1.2.3, MuJoCo 3.17.0, imageio 2.39.0, sofar 1.1.3 and spatialaudiometrics 0.0.8. Set OMP, MKL and OpenBLAS thread counts to one. We forced weights-only PyTorch loading. The MA-1075 payload test additionally used a local `torch.serialization.safe_globals` context for the bundled NumPy ndarray, dtype, float32 dtype class and array reconstruction function. This step fixed a loader error. The original ML-1M archive was hash-checked first. Imageio was needed for Gymnasium's imports.

Run `python -B recheck.py 350 /path/to/ma-350-multimodal-mirror-posterior-codebook` analogously for 350, 352, 583, 585, 586, 760, 1018 and 1120 with NumPy 2.3.5. For 1018 use `ATEN_CPU_CAPABILITY=avx2`, `MKL_CBWR=AVX2` and PyTorch without optional opt_einsum. The output reports deviations, including failures of the original tolerances. Recheck scripts import historical research code. Inspect the source before execution. MA-945 and MA-1097 use the named original scripts with files from their source manifests. All external model and data files stay outside Git.

## Updating this index

Add each confirmed protocol or separate follow-up to PINS.csv with its result commit and the Git blobs for its actual files. Keep local statuses separate for different protocols. Check the source data and manifest, run `verify.py --git-dir /path/to/local/mirror.git --write`, then `build.py`, then the three check commands and the repository registry integrity test. The verifier recomputes object identity for the commit, all traversed trees and each pinned file. Missing boolean fields in CHECKS.csv indicate an unrecognized or omitted field. A table row may be a placeholder, a summary or an actual observation.

## Deployment comparisons

The [paired DOFA comparison](dofa/README.md) adds an offline Japanese chart of quality, serialized bytes, generation time, batch time and dense MACs across four evaluations in MA-1079 and MA-1080. Each evaluation has its own Pareto set. The chart keeps multiple measurements from the same candidate together and separates compiled catalogs from dynamic alternatives.
