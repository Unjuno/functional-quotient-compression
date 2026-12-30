# C33 | Soft bigram replication

H — Soft 32-bigram beats hard 32-bigram, soft unigram and hard unigram by .0005 macro NLL each with <=166 added bytes and <=1.2x CPU B32 latency vs hard unigram.

T — [1520011, 1520012, 1520013, 1520014, 1520015, 1520016]. Same backbone, independently calibrated output corrections, one selector per arm. CPU ms.

| mode | bytes | NLL | accuracy | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---:|---|
| hard0 | 13317 | 2.3383217 | 65.81% | 0.490 | 1.998 | 3.870 | True |
| hard32 | 13479 | 2.3377780 | 72.92% | 0.506 | 2.184 | 3.294 | False |
| soft0 | 13321 | 2.3377134 | 65.81% | 0.503 | 2.039 | 3.592 | True |
| soft32 | 13483 | 2.3368554 | 72.92% | 0.561 | 2.221 | 3.727 | True |

D — PROMISING. 6/6 gates.

Paired improvements over the strongest alternative per seed [0.0007474, 0.0007145, 0.0006377, 0.0005993, 0.000825, 0.0007055]. Beyond-additive improvement +0.0003142.

C — Sparse score increments can distort the balance of evidence between books. Higher label accuracy alone need not improve token likelihood.

U — Longer histories, calibration transfer and unseen works.
