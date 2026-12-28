# MA-676 · FAIL

H (hypothesis) — Threshold folding before rank-one expansion improves pruned quality over standard gating and small models.

T (fact) — Freeze 49f93913. Seeds 67601–03, twelve tasks, 96 train and 128 unseen inputs per task. Three tests and 21 reload checks.

D (fact) — Mean relative RMS and CPU timing.

|Method|Bytes|Error|µs/input|
|---|---:|---:|---:|
|Linear|1155|.740|.036|
|Sigmoid|1539|.333|.074|
|ReLU|1539|.242|.071|
|Random fold pruning|1539|.494|.082|
|Small fold|1539|.425|.062|
|Unpruned fold|4611|.155|.140|
|Mirror|1539|.496|.051|

Physical pruning reduced active atoms 24 to 8 and projection MACs 576 to 192.

D (interpretation) — FAIL. Magnitude pruning loses to the small-from-start fold and the shifted rectifier. Speed and storage improved over the full fold at a large quality cost.

C (counter-hypothesis) — Paired folds can cancel to express signed responses. Independent importance scores ignore cancellation. The GELU teacher also favors rectification.

U — No native MoLE, transformer or near-convergence evidence. A private correction should explicitly test missing signed information.
