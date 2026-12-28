# MA-633 · FAIL

H (hypothesis) — Cyclic layer registration preserves editing accuracy with lower storage under aligned and drifting updates.

T (fact) — Freeze f91295f1. Seeds 63301–03. Four layers, private ranks 0/2/4/8/16, two drift levels, eight controls and variants. Three tests and 240 reload checks.

D (fact) — Mean primary private rank four. Bytes include bases. Timing is per bank at 15% drift.

|Method|Aligned B|Aligned error|Drift B|Drift error|µs|
|---|---:|---:|---:|---:|---:|
|Direct|18266|0|23661|0|.13|
|Joint 6|18470|.427|18471|.443|1.80|
|Joint 12|20611|.216|20612|.260|3.36|
|Separate 6|17508|<.00001|20597|.192|1.72|
|Shifted table|18153|<.00001|18152|.129|44.52|
|Mean|17980|.861|17980|.861|3.90|
|Shifted plus sparse|18522|<.00001|19152|.108|80.49|
|Mirror|17560|<.00001|17564|.166|66.91|

Locality leakage is zero. The Mirror edit payload averages 2144 B under drift.

D (interpretation) — FAIL. Drift error exceeds .12. Aligned separate SVD costs 52 fewer bytes than Mirror with comparable quality. NPZ compresses repeating data across layers.

C (counter-hypothesis) — Independent drift violates the canonical table assumption. Even retaining the complete shifted mean leaves .129 error.

U — Synthetic aligned positive control, no native MEMIT or inference of unknown edits. Locality excludes overlapping keys.
