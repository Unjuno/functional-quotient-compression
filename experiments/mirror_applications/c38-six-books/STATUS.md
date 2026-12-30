# C38 | Six books

H — Six soft unigram rows beat best validation-selected three pooled pairs and no correction by .002 macro NLL each, improve >=4 books vs pooled, <=500 extra bytes vs pooled and <=1.2x B32 time.

T — [1570011, 1570012, 1570013]. Uniform mean over six books. CPU ms. All arms use the same checkpoint per seed.

| mode | bytes | NLL | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---|
| none | 13076 | 2.3360766 | 0.363 | 1.624 | 2.305 | True |
| pooled3 | 13448 | 2.3298812 | 0.460 | 1.960 | 2.798 | True |
| hard6 | 13802 | 2.3283886 | 0.406 | 1.978 | 2.629 | True |
| soft6 | 13802 | 2.3279573 | 0.452 | 2.046 | 2.747 | True |

D — FAIL. 1/3 gates.

NLL reduction from pooled3 to soft6 in book order [0.000852, -0.000347, -0.000924, 0.005489, -0.000658, 0.007132].

C — Six rows store more distribution information. Pooling can lose signal even if the network has no extra independent functions.

U — Matched total storage, independent capacity and cross-corpus transfer.
