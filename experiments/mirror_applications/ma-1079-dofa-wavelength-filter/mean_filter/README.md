# MA-1079 AM-04 · Preserve one spatial projection across wavelengths

[Plan](PROTOCOL.json) · [Prepared files](runs/PREPARED.json) · [Status](STATUS.md)

The previous known-band repair isolated a nearly constant spatial mode. The new generator retains that mode directly from the pretrained projection for any wavelength and context. Neither color labels nor a list-indexed filter residual are used in the new compression. A native readout for each of the two spectra is inherited and charged.

For each band, the original kernel is an affine function of its native 128-dimensional context. Arrange the result into 256 spatial rows and 768 channels. Define a sign vector over spatial rows, with all entries one for the mean arm or alternating signs in both axes for the checkerboard. Take the signed average of every column of the affine weight tensor and its intercept. Store the resulting 768 × 129 map. Remove the same component from every compressed basis atom, then add back the sign vector times the generated channel statistic at prediction time. A channel-only view commutes with the spatial projection. Both arms have the same representation size and dense MACs. A full additional atom at rank 9 tests whether storing more arbitrary basis directions would suffice.

The projection is a simple non-orthogonal control. The separate comparison of an orthogonal channel transform to an unrestricted transform after matching means addresses specificity. See [source provenance](../SOURCES.md) and the [previous matched task](../matched/README.md).

## Measurement and reproduction

The frozen original projection is only needed to produce the compressed artifact and the native baseline. Open-list prediction uses the serialized affine projection of the designated spatial component together with the centered bank and the original small wavelength network. The sign pattern is deterministic from its paid flag. The storage number includes both spectrum-specific trained heads and the dispatch file. The same 455 sites are used for both nine-band inputs. A hidden channel projection uses 128 × 768 multiply-accumulate operations per band. Reconstruction additionally broadcasts the signed 768-vector over the patch. This pointwise work is included in wall time and omitted in the dense MAC proxy. The reconstructed filter and bias are transient, except for the explicitly compiled catalog.

Run [the parent setup](../README.md) in a separate external cache and use its `verification/restore.py`. From the AM-02 directory, restore the two matching readouts, sample history and compiled catalog, then replay the measured files.

```bash
export PYTHONPATH=../source:source OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
python -B verification/restore.py
cd ../mean_filter
export PYTHONPATH=../source:../matched/source:source
python -B verification/replay.py --full
python -B verification/tables.py
python -B verification/visual.py
```

The verifier recomputes the new projections, compares file hashes and materialized spatial statistics, reproduces the reserved sites and independently scores the predictions. In the original cache the default verifier hashes all feature files and regenerates their first and last batches. Passing `--full` recreates all features in temporary storage. Optional browser checks use Playwright with Chromium in `verification/browser.py`. The original setup program `source/moment.py` cannot overwrite a completed freeze. The single-use `source/study.py` refuses a second audit.
