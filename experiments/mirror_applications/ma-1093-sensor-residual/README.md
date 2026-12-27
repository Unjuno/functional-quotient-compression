# MA-1093 • Paired DOFA residual storage

Use the CPU setup and hash-verified inputs from MA-1079 and MA-1080. Set EO to the directory containing work-1079, work-1080 and acg. The paired urban_lc imagery and masks come from [ACG Landsat Sentinel-2](https://huggingface.co/datasets/blossomiao/ACG-Landsat-Sentinel2-Benchmark/tree/f179cc72696ed1e3eb69e4dda7ddc3240a37137c). See the upstream attribution and MA-1080 data notes. No imagery or masks redistributed.

```bash
export MA1079_CACHE="$EO" MA1080_CACHE="$EO"
export PYTHONPATH=source:../ma-1080-dofa-sensor-wavelength/source:../ma-1079-dofa-wavelength-filter/source
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
mkdir -p runs
python -B source/run93.py dev
python -B source/run93.py fresh
python -B source/report93.py
python -B -m pytest -q tests
```

The scene partition is new to this experiment. The archive and benchmark have prior use. Four aligned band roles (blue, green, red, NIR) are read on the same region. Sentinel imagery is averaged 3×3 to match the Landsat sampling grid. Each predicted token is scored against counts of all valid ground truth pixels in its footprint. Scene confusion matrices are summed before computing seven-class mIoU over nonempty unions. Independent means separate exact compiled stems and a shared readout. Native retains the full wavelength generator. The compiled variants need no generator at deployment. Kernel index i means band floor(i/256) and row-major spatial offset i mod 256.

Each model pays the resized trunk with fixed geometry and sensor metadata plus the serialized deployment-specific package. The second package contains source and target biases, spectral kernel state, normalization and a single probe. The dynamic baseline pays the native generator file instead of compiled kernels and biases. The private column counts only row values and int16 indices. The extra and bytes columns include the actual file headers. Reconstruction occurs once and restores dense kernels for inference. No inference-memory or acceleration claim. Timing reports one batched target encoding and mean probe latency, excluding disk, reconstruction and training. The three probes use different 85% tile subsets from the same training scenes. No claim of three independent geographic worlds.

Synthetic endpoints hold images and labels fixed but vary the target kernel. They isolate correlation in weight space and may produce weak targets. Quality comparisons are within each condition. FREEZE.md defines support and the decision rule.
Regenerate CURVES.png with python -B source/plot93.py after scoring (matplotlib).
