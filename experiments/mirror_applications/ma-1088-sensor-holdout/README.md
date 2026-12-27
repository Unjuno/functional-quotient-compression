# MA-1088 • Cross-instrument land-cover readout

Use the MA-1079 and MA-1080 CPU environment and cache preparation, with the same external cache for both. The archive, tile index, native generator and resized trunk are hash checked. MA-1080 documents the paired urban_lc source and fixed band order. No MA-1080 sensor-specific training statistics or probe weights are reused.

```bash
export MA1079_CACHE="$EO" MA1080_CACHE="$EO"
export PYTHONPATH=source:../ma-1080-dofa-sensor-wavelength/source:../ma-1079-dofa-wavelength-filter/source
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
mkdir -p runs
python -B source/run.py dev
python -B source/run.py fresh
python -B source/score.py
python -B -m pytest -q tests
```

L means source Landsat and target Sentinel-2. S means the reverse. The reference row always evaluates the source instrument. Each target uses its own known nominal wavelengths, except substitute which keeps the source wavelengths. Each classifier fits only its source features, without any paired regression. Both sensors use the same ROI, Sentinel averaged 3 by 3 for alignment. Ground truth pixel counts accumulated inside each of 64 tokens exclude void labels. Each prediction contributes those counts to one column of the scene confusion. Sum across scenes before scoring each seed. Seed subsampling varies the linear head only.

The serialized common package combines native generator file bytes and a fresh trunk serialization including architecture, band, scaling and label metadata. Each independent deployment adds one serialized classifier, input statistics, method metadata and any fitted map. Temporary tensors and the other direction are not part of that deployment. Logs include payload hashes, per-scene confusions, map construction timing and fitting times. The batch FPS estimate adds one native kernel generation timing to each method, including the source substitution and reference rows as a common proxy. It excludes disk, labels, fitting and offline map solves.

For the descriptive attribution replay use `python -B source/run.py swaps` and `python -B source/swaps.py` before tests. This repeats all original conditions. The report generator checks per-scene confusion equality across all original rows. The two additional conditions combine the generated source weight with target bias or the target weight with source bias. Both evaluate on target images.
