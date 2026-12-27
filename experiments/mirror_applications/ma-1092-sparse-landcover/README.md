# MA-1092 • Sparse binary DOFA extension

Use the MA-1079 CPU environment and its external cache including native.st and trunk.st. MA-1087 records supply prior validation exclusions. EuroSAT spatial train and validation lists and archive are hash checked. Run here with MA1079_CACHE pointing to the cache.

```bash
export EO="$MA1079_CACHE" PYTHONPATH=source:../ma-1079-dofa-wavelength-filter/source
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
mkdir -p runs
for stage in dev fresh; do
 python -B source/features92.py "$stage"
 python -B source/train92.py "$stage"
done
python -B source/score92.py
python -B source/half92.py
python -B -m pytest -q tests
```

Task order is forest vs highway, river vs residential, annual vs permanent crops, herbaceous vegetation vs pasture, industrial vs sea/lake. Each is a separate binary query. The first two tasks establish the shared decision vector. Both old and new View heads rotate normalized input feature pairs before this fixed linear readout. Independent methods omit that vector from deployment. Gate uses the same number of pair gains as View angles. Wrong address cycles the three new heads. Half precision replay stores FP16 task parameters with dtype in safetensors headers and casts to float for inference. See FREEZE.md and AMENDMENT.md.
