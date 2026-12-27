# MA-1095 | Cross-sensor HLS transfer

Use the MA-1085 EO cache setup and MA-1079 DOFA weights. HLS chips and GPP from [IBM NASA](https://huggingface.co/datasets/ibm-nasa-geospatial/hls_merra2_gppFlux), CC BY 4.0, AmeriFlux and ICOS Warm Winter 2020. The sample is complementary to MA-1085 within the same corpus. See FREEZE.md and REPAIR.md.

From this directory set MA1079_CACHE equal to EO and run with the shared Torch environment, OMP and MKL threads 3 and OpenBLAS threads 1.

```bash
export PYTHONPATH=source:../ma-1085-prithvi-season/source:../ma-1079-dofa-wavelength-filter/source:../source
for split in dev fresh
do
  python source/panel95.py "$split"
  python source/encode95.py "$split"
  python source/train95.py "$split"
done
python source/report95.py
python -m unittest discover -s tests
```

For saved-output verification only, run the last command with the metadata cache. The heads logs contain all tower predictions. Encoder logs include chip names, output hashes and serialized payload hashes. Time measurements vary across runs.
