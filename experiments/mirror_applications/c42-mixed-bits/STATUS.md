# C42 | Mixed precision

H — Mixed precision beats uniform Q4 and random allocation by .0005 macro NLL each, improves >=4 books vs Q4 and takes <=1.2x Q4 latency at identical bytes.

T — [1610011, 1610012, 1610013]. Uniform mean over six books. CPU ms. All arms use the same checkpoint per seed.

| mode | bytes | NLL | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---|
| none | 13076 | 2.3433517 | 0.309 | 1.484 | 1.783 | True |
| pooled3 | 13448 | 2.3365824 | 0.407 | 1.728 | 2.136 | True |
| hard6 | 13802 | 2.3348627 | 0.398 | 1.807 | 2.215 | True |
| soft6 | 13802 | 2.3344419 | 0.399 | 1.838 | 2.303 | False |
| q4six | 13448 | 2.3343271 | 0.394 | 1.829 | 2.136 | True |
| mixed | 13448 | 2.3364846 | 0.409 | 1.824 | 2.313 | False |
| random | 13448 | 2.3347995 | 0.412 | 1.818 | 2.197 | True |

D — FAIL. 0/3 gates.

NLL reduction from q4six to mixed in book order [-0.006744, -0.00409, -0.001096, -0.003784, -0.002032, 0.004801].

C — Quantization clipping may erase rare informative tokens. Variance can prioritize rare characters with little impact on average likelihood.

U — Independent capacity and cross-corpus transfer.
