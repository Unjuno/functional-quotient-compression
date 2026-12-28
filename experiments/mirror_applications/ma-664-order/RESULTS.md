# MA-664 · FAIL

H (hypothesis) — An input-conditioned order switch and rank-one private correction improve the selective recurrence frontier over precomputed products.

T (fact) — Freeze 2fd941ee. Seeds 66401–03. Sixteen tasks each, 64 held steps, private ranks 0/1/4/16. Three tests and 84 reload checks.

D (fact) — Mean rank-one results.

|Method|Bytes|NMSE|MACs|µs/step/task|
|---|---:|---:|---:|---:|
|Static|3074|.54169|288|1.69|
|Two full tables|32834|.03975|256|1.34|
|Cached products|4162|.03975|288|1.90|
|No residual|2114|.04111|512|3.15|
|Rank two|6210|.03975|576|2.97|
|Sparse|4114|.04030|537|6.65|
|Mirror|4162|.03975|544|3.68|

Rank sixteen NMSE was .05898 for Mirror and .05294 for sparse.

D (interpretation) — FAIL. Dynamic selection matters, but two orderings require only two cached matrices, exactly the same count as the factors. The cached control matches quality and uses less computation. MA-660 instead lost to faster adaptation from direct phase observations.

C (counter-hypothesis) — With a larger order set the cached table could grow faster than the factor bank. This remains untested.

U — Synthetic fully observed operators. No learned selective Mamba task, capacity or deployment speed claim.
