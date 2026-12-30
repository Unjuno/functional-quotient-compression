# C34 | Alternate books

H — Soft 32-bigram beats hard 32-bigram, soft unigram and hard unigram by .0005 macro NLL each with <=166 added bytes and <=1.2x CPU B32 latency vs hard unigram.

T — [1530011, 1530012, 1530013, 1530014, 1530015, 1530016]. Same backbone, independently calibrated output corrections, one selector per arm. CPU ms.

| mode | bytes | NLL | accuracy | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---:|---|
| hard0 | 13091 | 2.3789274 | 86.08% | 0.473 | 1.965 | 4.778 | True |
| hard32 | 13253 | 2.3784881 | 90.72% | 0.477 | 2.135 | 3.133 | True |
| soft0 | 13095 | 2.3788357 | 86.08% | 0.461 | 2.074 | 3.280 | True |
| soft32 | 13257 | 2.3784564 | 90.72% | 0.522 | 2.205 | 4.230 | True |

D — FAIL. 0/6 gates.

Paired improvements over the strongest alternative per seed [-1.29e-05, 1.93e-05, 3.81e-05, 3.61e-05, 3.68e-05, 4.75e-05]. Beyond-additive improvement -0.0000600.

C — Sparse score increments can distort the balance of evidence between books. Higher label accuracy alone need not improve token likelihood.

U — Longer histories, calibration transfer and unseen works.
