# MA-1072 · AM-03 · Independent follow-up on unknown-user handling

AM-02 motivated the hypothesis that a substantial part of the logloss gap arises from unknown-user hash outputs. This is a separate prospective check. The original decision stays fixed. No C/D ratings were inspected at registration.

**H.** The train-membership fallback reduces future BCE by .015 and improves AUC by .01 at small incremental state on each untouched time and user partition. Personalization must additionally help against an all-mean user and is compared with a smoothed item prior.

**T.** Reuse the [frozen DHE, GMF and private state](../FRESH_FREEZE.json) training settings without local tuning. Compare two equivalent membership codecs, static mean, zero and frequency-weighted alternatives, full, TT8, item prior and same-ID bias, gain and rotation. See [AM-03 protocol](PROTOCOL.json).

**D.** PROMISING for simple membership vs raw DHE. FAIL vs the joint full and prior comparison. FAIL for incremental item rotations. See [results](RESULTS.md), [90 records](RESULTS_CORE.csv) and [verification](VERIFICATION.json).

**C.** Unknown users may be better served by an ordinary smoothed item-rate predictor. Aggregate logloss could improve simply by avoiding individual user conditioning.

**U.** Two further MovieLens cohorts leave other services, hardware, production queries and capacity open.

## Replay

Use the [parent environment and licensed source](../README.md). Run these in this directory after checkout of the recorded protocol, code, freeze and results. Rebuilding the original six training blocks produced 90 byte-identical files. The verifier reads the original result records and compares them to the restored predictions and separate metric reductions. The exporter verifies an existing table if present.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s tests -v
python -B source/rebuild.py
python -B source/verify.py
python -B source/table.py
```

The original order on a clean branch was to commit the protocol and code, run `source/trial.py freeze`, commit that file and only then run `source/trial.py audit`. The run guard rejects existing results. Raw ratings, keys, weights and predictions stay outside Git. The CSV records standalone training and state creation times. It separates method-specific compute from batch timing.
