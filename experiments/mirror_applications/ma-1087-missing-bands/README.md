# MA-1087 • DOFA missing bands

Follow MA-1079 README for cache provisioning and native export (work-1079/trunk.st and native.st). This experiment uses its immutable source, weights, EuroSAT multispectral images and spatial lists. No prior predictions enter model fitting. From this folder with MA1079_CACHE set and the CPU environment from MA-1079 run

```bash
export PYTHONPATH=source:../ma-1079-dofa-wavelength-filter/source OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
mkdir -p runs
for s in dev fresh; do
 python -B source/features87.py "$s"
 python -B source/head.py "$s"
done
python -B source/score.py
python -B -m pytest -q tests
```

The records in runs contain masks, retained wavelengths, input IDs, labels, per-run predictions, payload digests and isolated timings. The full source TIFF is read for convenience. Only selected planes enter normalization and feature extraction. Availability is given by the input channel list. No image-dependent reconstruction of missing channels. A shared native hypernetwork emits the patch weights for the observed wavelengths. Per-mask kernels are generated once per batch group. The joint readout uses a common classifier. Mask adds a binary-mask logit embedding. View rotates pairs of features and gate scales those pairs. The classifier bank selects the first minimum Hamming distance entry. See FREEZE.md for training, calibration and scoring scope.

All conditions pay one native generator and trunk plus a safetensors head containing normalization, mask catalog and readout. Latency combines the measured feature pass, kernel generation and average head forward on the same images. No disk I/O or training in FPS. The encoder is run once per mask and shared in analysis. Isolated times are CPU batch measurements, not service latency.

For the post-result diagnostic run `python -B source/aware.py fresh` then `python -B source/compare.py`. The diagnostic uses the frozen head code with training inputs replaced by the calibration set and separate output files. See AMENDMENT.md.
