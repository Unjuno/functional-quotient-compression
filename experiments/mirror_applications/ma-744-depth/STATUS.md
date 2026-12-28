# MA-744 · FAIL

H (hypothesis) — Norm-dependent relation and depth rotations improve link ranking after restoring unseen propagation pairs.

T (fact) — Freeze 8e29d560. Nations seeds 74401–03, 150 Adam steps, 16 channels, three layers. Three tests and 18 reload checks.

D (fact) — Mean filtered test MRR and full-graph CPU timing.

|Mode|Bytes|Restored|Masked|Hits@1 restored|µs|
|---|---:|---:|---:|---:|---:|
|Composition|20316|.71460|.71522|.56882|403|
|Cartesian|25596|.70405|.71422|.55556|5979|
|Gain|22172|.71486|.71920|.56799|516|
|Trig|22172|.70742|.72052|.55721|5943|
|R-GCN|33484|.68752|.70229|.53731|503|
|Mirror|22172|.70742|.72052|.55721|5996|

D (interpretation) — FAIL. The angular addition formula yields the same ranking and storage. Restoring edges costs Mirror .0131 MRR vs .0006 for composition.

C (counter-hypothesis) — Restoring messages shifts neighborhood statistics. The Cartesian comparison is weak because isolated parameter cells never train.

U — No relation-level holdout or independent dataset. MA-743 and MA-744 both lose to ordinary composition when adding message transforms. Pause further transforms in this setting. Redesign around frozen representations and test new relations with disjoint support and query facts. The phase alias alone does not explain MA-743.
