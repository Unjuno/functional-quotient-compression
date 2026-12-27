# MA-1089 • Resolution extrapolation at the AnySat projector

Use the environment, PASTIS-HD license and cache preparation of MA-1081 with its verified AnySat three-modality release, train/test sensor tensors and target files. The experiment uses its frozen split, hashes and open record. No new upstream code edits. Work inside this folder.

```bash
export MA1081_CACHE="$EO" PYTHONPATH=source:../ma-1081-anysat-sensor-scale/source
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
mkdir -p runs
python -B source/run89.py dev
python -B source/run89.py fresh
python -B source/report89.py
python -B -m pytest -q tests
```

The published PASTIS-HD tensors contain 240 m crops. S1 and S2 stacks have four dates and 24×24 spatial samples per date. Coarsening averages disjoint blocks, then repeats means on the same grid before per-stack normalization. This changes effective sample spacing while retaining the native 10 m input interface. The relative raw loss uses squared reconstruction error divided by variance across the entire stack collection per modality. Different physical units contribute with their original scaling.

The sensor projector returns 36 patches each with 16 subpatches of width 768. A temporary hook applies a correction before the frozen spatial and temporal fusion path. Alignment uses only original and 2× training tensors. The five-way shared linear probe sees original resolution features only. Ratio 1 is the unmodified reference. Tests compare equal-operator rows, counts, state hashes, pricing and decision. The native payload includes unused SPOT state. Each method adds a serialized readout, metadata and fitted maps for both modalities. Method-level files are reconstructed in memory. Wall time includes the batched forward and head, excluding disk, coarsening, map fitting, deserialization and evaluation.

Run `python -B source/sensitivity.py` for descriptive paired leave-one-site-out comparisons and `python -B source/replay89.py` before the test suite. The latter independently refits the frozen maps and probes. It reconstructs byte streams with each possible metadata key order while holding the tensor body and all header values fixed. Every stored length and digest must be reproduced.
