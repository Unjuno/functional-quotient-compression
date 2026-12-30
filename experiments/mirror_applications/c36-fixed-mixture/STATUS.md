# C36 | Fixed mixture

H — At common scale 0.5 and fixed soft temperature 4, soft32 beats hard32 by >=.0005 macro NLL in each corpus at <=4 additional bytes and <=1.2x B32 time.

T — [1550011, 1550012, 1550013] within each corpus. Low and high refer to bottom and top quartiles of the score gap within each book.

| mode | bytes | NLL | low NLL | high NLL | low accuracy | high accuracy | ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| A-hard32-fixed | 13479 | 2.3454366 | 2.3441437 | 2.3505745 | 54.97% | 85.53% | 2.076 |
| A-soft32-fixed | 13483 | 2.3453768 | 2.3435427 | 2.3506953 | 54.97% | 85.53% | 2.071 |
| A-hard32 | 13479 | 2.3453414 | 2.3447824 | 2.3497802 | 54.97% | 85.53% | 2.105 |
| A-soft32 | 13483 | 2.3443047 | 2.3429413 | 2.3489745 | 54.97% | 85.53% | 2.118 |
| B-hard32-fixed | 13253 | 2.3888044 | 2.3731277 | 2.3897659 | 77.01% | 98.28% | 1.975 |
| B-soft32-fixed | 13257 | 2.3883490 | 2.3715942 | 2.3897633 | 77.01% | 98.28% | 2.047 |
| B-hard32 | 13253 | 2.3867754 | 2.3701830 | 2.3893717 | 77.01% | 98.28% | 1.989 |
| B-soft32 | 13257 | 2.3867713 | 2.3701772 | 2.3893736 | 77.01% | 98.28% | 2.014 |

D — FAIL. Gates out of three {'A': 0, 'B': 1}.

C — Margin also tracks local text composition. The same fixed temperature may over-smooth confident decisions. This comparison does not isolate uncertainty causally.

U — Transfer to novel domains and learned routing.
