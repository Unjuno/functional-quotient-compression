# MA-1066 status

## 2026-12-26 · UNTESTED

[AM-01](AMENDMENT.md) corrected offsets and model placement. All 17 CPU tests passed. Native CUDA training, serialized payload and GPU QPS remain open. ML-1M is retired for confirmation. [Verification](VERIFICATION.json)

## Historical preparation · 2026-11-26

Phase: SCREENING preparation. The protocol, runner, controls, audit-freeze utility, and upstream dependency are pinned; earlier 3 CPU view tests passed. The latest GPU Control registration for source commit `962a437aded21193b1379262e6d4601c3f67753a` (`673f420ee50143cc8224ce91e806de4c`) has a configured profile but `can_prepare=false` and source readiness unchecked; inspect/preview return `TRAINING_EXPERIMENT_MANIFEST_INVALID`. The worker has CPU-only PyTorch and no CUDA device. No training, fresh audit, payload measurement, or QPS measurement has been performed. Details are in [FEASIBILITY.md](FEASIBILITY.md).

The hypothesis remained untested. The old launch plan is superseded by AM-01.

Prior-art reference: PA340, TT-Rec / TT-EmbeddingBag. Upstream FBTT-Embedding commit: `b95947ccd32cf9ab851242cc606562f2a74d9efa`.
