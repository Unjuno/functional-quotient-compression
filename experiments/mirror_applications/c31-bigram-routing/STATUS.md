# C31 | Sparse bigrams

H — Top 128 bigram features raise macro routing accuracy by >=.05 and lower macro NLL by >=.001 vs unigram at <=700 extra bytes and <=1.20x CPU median batch32.

T — [1500011, 1500012, 1500013, 1500014, 1500015, 1500016]. Same backbone and output correction, one selector per arm. CPU ms.

| mode | bytes | NLL | accuracy | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---:|---|
| uni | 13317 | 2.3290186 | 68.21% | 0.470 | 1.964 | 2.796 | True |
| bi32 | 13479 | 2.3286491 | 75.74% | 0.506 | 2.121 | 3.028 | True |
| bi128 | 13959 | 2.3286337 | 78.72% | 0.491 | 2.158 | 3.065 | True |

D — FAIL. 1/6 gates.

C — Sparse score increments can distort the balance of evidence between books. Higher label accuracy alone need not improve token likelihood.

U — Longer histories, separately calibrated selection and unseen works.
