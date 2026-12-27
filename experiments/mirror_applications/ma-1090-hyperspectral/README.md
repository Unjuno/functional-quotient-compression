# MA-1090 • Continuous band-center interpolation

Use the MA-1079 CPU environment and upstream cache (including native.st), plus pyarrow 27.0.0. In this folder set MA1079_CACHE and EO to the same external cache. Only the first shard in each of folds 0 and 4 is required. Shards are verified against sources.json. After extraction the parquet caches are optional.

```bash
export PYTHONPATH=source:../ma-1079-dofa-wavelength-filter/source
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
mkdir -p runs
for s in dev fresh; do
 python -B source/extract90.py "$s"
 python -B source/run90.py "$s"
done
python -B source/score90.py
python -B -m pytest -q tests
```

Source and attribution — [musmb AVIRIS-C California multilabel](https://huggingface.co/datasets/musmb/aviris-ca-multilabel/tree/78d5e6b2f30926e01b9fd7a6e3a836dcbcba0930), CC BY 4.0. NASA/JPL AVIRIS-Classic L2 calibrated reflectance and USDA NASS Cropland Data Layer derived labels. Calibration table reproduced unchanged. The released wavelengths and FWHM values are medians over headers. Raw inputs stay outside Git. The report uses the first date passing published quality checks, not a temporal classifier.

The 12 slots sample the visible and near-infrared part of 155 released bands. Development offsets are in release index space. DOFA receives floating-point wavelengths in nanometers. PCA extracts right singular vectors of the native generator output over three calibration lists. Rank models regress the generator matrix onto this basis. View fits an orthogonal block transform of the first eight atoms and alternates coefficient projection with residual alignment. Free replaces orthogonality by regularized least squares. Transpose reverses the map only at inference. Linear and nearest lookup use explicit kernel anchors. Native and low-rank methods retain wavelength-conditioned bias. See FREEZE.md for exact readout and missing-value policy.

Timing covers CPU generator and encoder computation and one head per seed averaged, excluding disk and input standardization. Compressed generators include construction of the context module in reported timing. Native starts from a loaded generator, so timing does not establish steady-state acceleration. Each method pays one probe, resized trunk, stem and complete calibration table.

Run `python -B source/run90.py diagnostic` and `python -B source/diag90.py` before the test suite for the exploratory comparison. The latter checks all original predictions and stem hashes. Hybrid rows pay the complete native and lookup files. Their logged stem hash identifies the lookup portion, with the native portion in the native row.
