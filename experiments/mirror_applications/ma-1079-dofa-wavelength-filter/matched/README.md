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
