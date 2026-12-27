# MA-1085 • Tower productivity screen

Use Python 3.12, torch 2.6 CPU, timm 0.9.2, numpy 2.2.6, rasterio 1.4.4, einops 0.8.2, requests, safetensors and pytest. Set EO to an external cache, PYTHONPATH=source, MKL_NUM_THREADS=3, OMP_NUM_THREADS=3, OPENBLAS_NUM_THREADS=1. Clone torchgeo/terratorch commit 1d45f7fcb3b4f70f84c918afefe96cabfad98434 under EO/terratorch.

Use Hugging Face ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL revision 335eadc2c45ad5abe7bd307223e1c48c5b60c41b. Save Prithvi_EO_V2_tiny_TL.pt in EO, SHA256 d47326db9bad502b611f73e3e3f3a0e68b7b82640d67c22c795417f7209f8d70. Use ibm-nasa-geospatial/hls_merra2_gppFlux revision ab7528a37866a88f49347cb847c02cda95c71ba6 (CC BY 4.0, HLS, AmeriFlux and ICOS Warm Winter 2020, see dataset card for tower citations). Save dataset API revision response with blobs=true as flux85.json and data_train_hls_37sites_v0_1.csv with prefix 85 in EO. Image hashes checked at load.

```bash
mkdir -p runs
for split in dev fresh; do
  python -B source/data.py "$split"
  python -B source/encode.py "$split"
  python -B source/train.py "$split"
done
python -B source/score.py
python -B -m pytest -q tests
```

Eight roles index a shared classifier via pair rotations. The gate acts on the same feature pairs. Rank three uses additive quarter and platform codes projected through a common 192 by 3 matrix. Private heads have separate biases. All models receive native time and position. Wrong addresses are evaluated on the fitted View. Platform F1 columns pool rows within platform before seed averaging. Primary score weights sites equally.
