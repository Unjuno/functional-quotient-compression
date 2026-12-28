# MA-634 · FAIL

H (hypothesis) — Two explicitly addressed exceptions per fact recover edits at high reuse with less storage than rank six or direct updates.

T (fact) — Freeze c3601dcb. Seeds 63401–03, ranks 0/2/4/8/16, consistent and scrambled addresses, 16 facts including four diagonal probes. Three tests and 270 reload comparisons.

D (fact) — Primary rank zero, two spikes, high reuse. Mean total bytes and diagonal relative error.

|Method|Bytes|Error|µs/bank|
|---|---:|---:|---:|
|Direct|6590|0|.06|
|Rank two|5218|.287|1.25|
|Rank six|6004|.265|1.44|
|Least squares|5894|.367|7.55|
|Least squares + two|6354|.251|16.08|
|Relation + two|5680|.831|11.66|
|Median|5756|.447|9.50|
|Mirror two|6228|.342|17.87|
|Mirror eight|6480|.168|14.62|

Leakage was zero by one-hot construction. Scrambling raised Mirror two error to .830. On clean additive targets without spikes, median errors were .350–.497 and least squares below 1e-14.

D (interpretation) — FAIL. The main problem predates exception storage. With only three samples per row or column, alternating medians failed to recover even the clean signal. MA-633 failed under drift despite clean recovery, so the two failures have distinct causes.

C (counter-hypothesis) — Joint robust regression may prevent prototype bias from consuming the private budget. A future test should first verify clean recovery.

U — No native MEMIT, overlapping keys, generalization to unknown facts or broad conclusion about sparse storage.
