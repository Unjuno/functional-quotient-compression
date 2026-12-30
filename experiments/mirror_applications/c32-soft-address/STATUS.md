# C32 | Soft addresses

H — Soft unigram beats hard unigram and hard 32-bigram by .0005 macro NLL each with <=4 added bytes vs hard unigram and <=1.2x CPU B32 time.

T — [1510011, 1510012, 1510013, 1510014, 1510015, 1510016]. Same backbone, independently calibrated output corrections, one selector per arm. CPU ms.

| mode | bytes | NLL | accuracy | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---:|---|
| hard0 | 13317 | 2.3447718 | 66.41% | 0.413 | 1.868 | 2.935 | True |
| hard32 | 13479 | 2.3442495 | 71.88% | 0.463 | 2.027 | 2.728 | True |
| soft0 | 13321 | 2.3442603 | 66.41% | 0.433 | 1.891 | 2.911 | True |
| soft32 | 13483 | 2.3434453 | 71.88% | 0.469 | 2.031 | 3.055 | True |

D — FAIL. 0/6 gates.

C — Sparse score increments can distort the balance of evidence between books. Higher label accuracy alone need not improve token likelihood.

U — Longer histories, calibration transfer and unseen works.
