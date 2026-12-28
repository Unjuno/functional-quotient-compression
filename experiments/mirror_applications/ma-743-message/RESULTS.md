# MA-743 · FAIL

H (hypothesis) — Relation-specific half-space folds improve filtered ranking over multiplicative composition and matched controls.

T (fact) — Freeze 5feba2db. PyKEEN Nations, validation seed 743, test seeds 74301–03. Width 16, 200 full-batch Adam updates. Three tests and 21 reload checks.

D (fact) — Mean test scores and CPU time per graph.

|Method|Bytes|MRR|Hits@1|µs|
|---|---:|---:|---:|---:|
|DistMult|6464|.7580|.6376|24.6|
|Composition|18268|.7360|.5987|131.6|
|Gain|20028|.7360|.5920|188.8|
|ReLU|20028|.7177|.5697|152.4|
|Linear reflection|20028|.7346|.5962|411.5|
|R-GCN basis|22220|.7371|.6012|116.9|
|Mirror|20028|.7254|.5829|371.4|

D (interpretation) — FAIL. Mirror is larger, slower and less accurate than composition. DistMult has the best observed scores and lowest storage.

C (counter-hypothesis) — Folding collapses opposite projections. On this small graph neighborhood aggregation may itself add limited information.

U — Same graph as earlier work, only initialization seeds fresh. No unseen relation, full CompGCN implementation or large-graph evidence.
