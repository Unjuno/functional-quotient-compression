# MA-1094 • Cross-sensor uncertainty and fallback

Use the MA-1084 CPU environment, upstream checkouts and verified TerraMind weights. Set EO to the same external cache. See MA-1084 for the original source details and licenses. Paired observations are TerraMesh validation prefixes pinned to ada84038b9d383d44e62fd2ee71a7535e112489e, derived from MajorTOM (CC BY-SA 4.0). The repository stores checksums, paired acquisition IDs, site metadata and scores. No raw tiles or pretrained weights redistributed.

```bash
export PYTHONPATH=source:../ma-1084-terramind-translation/source
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
mkdir -p runs
python -B source/run94.py dev
python -B source/run94.py fresh
python -B source/score94.py
python -B -m pytest -q tests
```

The three frozen .st files are sufficient to skip dev. Rebuilding may reorder safetensors metadata keys. For audit against the archived hashes use the committed files. MA-1084 supplies the two native TerraMind-Tiny generators, joint trunk serialization, PCA and block rotations, pixel tokenizers, paired site selection and seeded inference. The raw target is reserved for scoring. Within a sample both draws depend on the same observed modality. Their difference is a heuristic uncertainty score. Rejection is computed before comparing against the other instrument. Training-only channel means and source-only ridge estimates are controls. A rejected estimate would require actual sensor observation for applications needing measured values.

All MAE values use released channel standard deviations. Detail subtracts each channel's spatial mean separately from prediction and observation. Constant detail measures the error of predicting zero spatial variation after centering. Center MAE is evaluated on the 32×32 center in both conditions. The fallback column mixes generated estimates on accepted sites with affine predictions on rejected sites. Timing sums both native forward calls and fallback evaluation, excluding disk, loading, RNG reset, metric computation and preprocessing. Each timed call includes the tokenizer and four diffusion steps. FPS counts paired estimates, not individual draws. Both entire tokenizer releases and a single deduplicated generator bundle plus thresholds and fallback state are charged.
