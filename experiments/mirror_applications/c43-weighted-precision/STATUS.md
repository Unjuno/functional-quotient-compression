# C43 | Weighted precision

H — Weighted mixed beats Q4, variance and random by .0005 macro NLL each at equal bytes, improves >=4 books vs Q4 and <=1.2x Q4 B32 latency.

T — [1620011, 1620012, 1620013]. Uniform mean over six books. CPU ms. All arms use the same checkpoint per seed.

| mode | bytes | NLL | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---|
| none | 13076 | 2.3374582 | 0.318 | 1.525 | 2.124 | True |
| pooled3 | 13448 | 2.3312084 | 0.409 | 1.763 | 2.192 | True |
| hard6 | 13802 | 2.3300170 | 0.404 | 1.857 | 2.300 | False |
| soft6 | 13802 | 2.3294654 | 0.411 | 1.853 | 2.442 | True |
| q4six | 13448 | 2.3296666 | 0.399 | 1.867 | 2.412 | True |
| mixed | 13448 | 2.3314653 | 0.408 | 1.877 | 2.452 | False |
| random | 13448 | 2.3298658 | 0.393 | 1.896 | 2.384 | False |
| weighted | 13448 | 2.3290545 | 0.405 | 1.879 | 2.774 | True |

D — PROMISING. 2/3 gates.

NLL reduction from q4six to weighted in book order [0.001417, 0.000203, 0.001279, 3.5e-05, 0.00129, -0.000552].

Weighted log-score MSE [('q4six', 0.054136), ('mixed', 0.05611777), ('random', 0.0556261), ('weighted', 0.05062908)].

C — Quantization clipping may erase rare informative tokens. Variance can prioritize rare characters with little impact on average likelihood.

U — Independent capacity and cross-corpus transfer.
