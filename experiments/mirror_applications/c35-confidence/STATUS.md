# C35 | Confidence strata

H — In each corpus, soft32 vs hard32 improves macro NLL in the lowest routing-margin quartile by >=.0005 and >=.0005 more than in the highest quartile. Top-one accuracy lower in low than high quartile.

T — [1540011, 1540012, 1540013] within each corpus. Low and high refer to bottom and top quartiles of the score gap within each book.

| mode | bytes | NLL | low NLL | high NLL | low accuracy | high accuracy | ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| A-hard32 | 13479 | 2.3392887 | 2.3426423 | 2.3400018 | 55.36% | 89.14% | 2.371 |
| A-soft32 | 13483 | 2.3383923 | 2.3401466 | 2.3400615 | 55.36% | 89.14% | 2.307 |
| B-hard32 | 13253 | 2.3896715 | 2.3749598 | 2.3936605 | 76.50% | 99.43% | 2.118 |
| B-soft32 | 13257 | 2.3896212 | 2.3747494 | 2.3936605 | 76.50% | 99.43% | 2.164 |

D — FAIL. Gates out of three {'A': 3, 'B': 0}.

C — Margin also tracks local text composition. Temperature and scale were selected separately on validation. This comparison does not isolate uncertainty causally.

U — Transfer to novel domains and learned routing.
