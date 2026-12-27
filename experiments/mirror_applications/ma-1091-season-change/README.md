# MA-1091 • Calendar-conditioned temporal change

Use the Python CPU environment from MA-1085 plus pyarrow 27, EO pointing at an external cache. Clone torchgeo/terratorch at 1d45f7fcb3b4f70f84c918afefe96cabfad98434 as $EO/terratorch. Use ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL revision 335eadc2c45ad5abe7bd307223e1c48c5b60c41b file Prithvi_EO_V2_tiny_TL.pt under EO. The model and both input parquet files are SHA256 checked. The feature files are sufficient after extraction.

```bash
export PYTHONPATH=source OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
mkdir -p runs
for stage in dev fresh; do
 python -B source/encode91.py "$stage"
 python -B source/fit91.py "$stage"
done
python -B source/score91.py
python -B -m pytest -q tests
```

AVIRIS-C California multilabel data (musmb, Hugging Face revision 78d5e6b2f30926e01b9fd7a6e3a836dcbcba0930, CC BY 4.0), NASA/JPL reflectance and USDA NASS Cropland Data Layer labels. bands.csv copied unchanged. Window IDs encode the released 600 m spatial grid. A positive means any change in the 13 annual presence flags at the 10% coverage threshold. This can reflect rotation, threshold crossing or label error. No acquisition-time event labels are available.

Quarter rotations or pair gains act on each 192D timestamp before absolute differences. Native uses the same joint temporal encoding and classifier without transformations. Bias adds quarter-pair offsets. Rank two adds a bilinear interaction of ordered quarter and feature differences. Private has 16 independent classifiers. Calendar-only reads quarter pairs alone. The shifted diagnostic changes quarter indices at inference without changing the native timestamps. All image methods pay the serialized shared encoder, calibration table and one head including training statistics. Per-head time averages 30 in-memory passes. The encoder is timed on the full evaluation set once, excluding file access and band selection.
