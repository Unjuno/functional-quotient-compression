# MA-1079 · AM-02 · Spectrum-matched probes

[Parent report](../RESULTS.md) · [Preregistration](PROTOCOL.json) · [Status](STATUS.md)

**H · Hypothesis.** At a fixed DOFA trunk and separately calibrated native readouts, a learned orthogonal view should recover native accuracy with lower storage, perform useful extra work compared with a rank-8 ablation, and exceed the strongest ordinary open-list method at similar bytes.

**T · Design.** The first study trained its head on eight bands and evaluated on six. The descriptive swaps showed sensitivity to spectrum mismatch. For this new test the learned filter compressors, radiometry and complete ViT trunk are identical by file digest to the original study. Use two new nine-band lists. Native training-place features for each list are allowed when fitting the heads. No compressor sees these spectra in its fitting procedure. No per-method head changes.

Use new spatial test examples at least 2 km from the earlier test and 5 km from sampled training and validation locations. The supplied cell partition is deterministic and shared across all methods. These are additional sites of one dataset, with pairs drawn from the same sensor family.

## Readout controls

- The primary deployment contains two separately trained heads and a serialized configuration selector. Regularizers are chosen separately using 400 development locations only.
- The pooled control fits a single head to the same pairs of training observations using the geometric mean penalty. Pooled and separate heads use identical subsets within seed.
- The source control uses the original single head learned on eight bands for each of the original three seeds. Its seed number is recorded explicitly in the CSV. These are different sampling seeds, so the original head comparison is descriptive.

Each primary file bundle is charged once per seed across both configurations. The compiled control stores two exact sets of generated filters and cannot serve other band lists. Dynamic generation uses the unchanged open-list kernels. See the parent [data and software document](../SOURCES.md).

## Reproduction

Use the [parent environment and data](../README.md). From the parent directory, restore the original artifacts, then work in this folder.

```bash
export PYTHONPATH=source OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
python -B source/common.py
python -B verification/restore.py
cd matched
export PYTHONPATH=../source:source
python -B -m unittest discover -s tests -v
python -B verification/check.py --full
```

The replay path respects the committed single-use audit marker. It builds new files in temporary storage, verifies the selected probe configuration, checks fresh-site disjointness, repeats the native reference parity checks at nine bands, recomputes all predictions and scores and verifies the recorded time summaries. With the original external cache, omitting `--full` checks the first and last batch of every feature file regenerated from inference state and uses all remaining verified logged features for scoring. The initial run used `source/select_head.py`, then committed the plan and selection, then `source/evaluate.py` following [freeze](FREEZE.json). Reopening that audit path is intentionally disabled.

Macro F1 always averages over the fixed set of ten classes with absent-class F1 set to zero. Site counts and per-class confusion matrices are preserved. Relative comparisons use paired fixed panels. The classifier task mixes are different across panels. The classifier on a nine-band list operates on nine delivered bands of the spatially standardized EuroSAT patches, while the transferred source classifier originally saw eight. No test-dependent radiometry or category filtering is allowed.
