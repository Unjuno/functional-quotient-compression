# MA-953 · FAIL

H (hypothesis) — Hidden feature rotations improve force prediction at unseen task-relation combinations.

T (fact) — Freeze 1c1b03d2. Seeds 95301–03, 1536 training edges, 1024 per test condition, 400 Adam updates. Three tests and 36 reload checks.

D (fact) — Mean relative RMS and standard-distribution timing.

|Method|Bytes|Held|Wider|CPU µs/edge|
|---|---:|---:|---:|---:|
|Embedding|1600|.05057|.06921|.160|
|Gain|576|.06944|.09799|.139|
|Rank two|832|.10083|.10807|.182|
|Private|1280|1.03656|1.03174|.119|
|Basis|640|.10871|.08624|.148|
|Mirror|576|.08201|.09685|.221|

Mean equivariance deviations were below 2e-7 for every method.

D (interpretation) — FAIL. Equal-byte gains outperform rotation on primary error and time. Wider-distribution error slightly favors rotation over gains.

C (counter-hypothesis) — Stiffness is naturally multiplicative. A gain may match the teacher more directly. Private test heads receive no training.

U — No trajectory simulation, natural molecules or full multilayer EGNN benchmark.
