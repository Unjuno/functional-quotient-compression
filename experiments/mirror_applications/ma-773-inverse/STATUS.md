# MA-773 · FAIL

H (hypothesis) — Stack cancellation of inverse task operations improves composition runtime beyond native simplification while retaining invertibility.

T (fact) — Freeze 2ce948c0. Seeds 77301–03, 64 programs of length 12 per workload and 32 inputs each. Three tests and 45 reload checks.

D (fact) — Mean two-insertion workload. Calls count forward operations over all programs, each processing 32 inputs.

|Method|Bytes|Calls|Round trip ms|Cycle error|
|---|---:|---:|---:|---:|
|Original|9027|768|10.28|6e-8|
|Native reduced|8716|457|6.85|5e-8|
|Raw additive|9027|768|9.62|.1322|
|Independent|787267|768|10.79|6e-8|
|Mirror|8716|457|6.70|5e-8|

Mirror forward error about 6e-8 vs .0887 additive. Zero and four inserted pairs leave 677 and 227 calls on average.

D (interpretation) — FAIL. Cancellation removes about 41% of operations on the primary workload. Native and Mirror emit identical reduced schedules. Timing variation between identical execution kernels does not establish superiority.

C (counter-hypothesis) — Designed inverse pairs create the opportunity. Natural task sequences might rarely contain exact inverses.

U — No trained likelihood, approximate cancellation or large compiler benchmark.
