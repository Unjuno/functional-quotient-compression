# MA-1067 status

Phase: feasibility blocker recorded. No model trained and no audit data opened. The dedicated branch is separate from MA-1066.

**Blocking evidence:** the nearest prepared data/model lane is MovieLens 1M binary GMF (MA-1063..1065), which has one prediction task. It cannot test a field × task factorization, task interference, or held-out field-task cells. Reusing it with an invented split would change the hypothesis. The current official Criteo AI Lab site points to `CriteoClickLogs`, a 1 TB multi-objective dataset with CC-BY-NC-SA 4.0 terms; it is not a feasible worker-local substitute. MA-1067 is NOT ESTABLISHED pending a smaller permitted multi-task dataset and native MMoE/task-adapter implementation. A different CPU/GPU contract must be frozen before opening fresh data.
