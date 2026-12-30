# C37 | Confidence control

H — Soft32 beats equally tuned confidence-scaled top-one and hard32 by .0005 macro NLL each in both suites at the same bytes as confidence gating and <=1.2x its B32 time.

T — [1560011, 1560012, 1560013] within each corpus. Low and high refer to bottom and top quartiles of the score gap within each book.

| mode | bytes | NLL | low NLL | high NLL | low accuracy | high accuracy | ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| A-hard32 | 13479 | 2.3412390 | 2.3458994 | 2.3439140 | 56.03% | 87.71% | 2.281 |
| A-gate32 | 13483 | 2.3405775 | 2.3447072 | 2.3428799 | 56.03% | 87.71% | 2.427 |
| A-soft32 | 13483 | 2.3401176 | 2.3438769 | 2.3427170 | 56.03% | 87.71% | 2.263 |
| B-hard32 | 13253 | 2.3701946 | 2.3620258 | 2.3739250 | 75.16% | 99.81% | 2.078 |
| B-gate32 | 13257 | 2.3702604 | 2.3622810 | 2.3739252 | 75.16% | 99.81% | 2.046 |
| B-soft32 | 13257 | 2.3702186 | 2.3619611 | 2.3739349 | 75.16% | 99.81% | 2.056 |

D — FAIL. Gates out of three {'A': 1, 'B': 0}.

C — Margin also tracks local text composition. Downweighting uncertain corrections could explain apparent mixture gains. This comparison does not isolate uncertainty causally.

U — Transfer to novel domains and learned routing.
