# C39 | Matched row bytes

H — Six Q4 rows beat pooled3 by .001 macro NLL at identical bytes, improve >=4 books, trail soft6 by <=.001 and take <=1.2x pooled latency.

T — [1580011, 1580012, 1580013]. Uniform mean over six books. CPU ms. All arms use the same checkpoint per seed.

| mode | bytes | NLL | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---|
| none | 13076 | 2.3272760 | 0.321 | 1.560 | 2.111 | True |
| pooled3 | 13448 | 2.3207358 | 0.436 | 1.853 | 2.448 | True |
| hard6 | 13802 | 2.3195627 | 0.413 | 1.946 | 2.578 | True |
| soft6 | 13802 | 2.3192824 | 0.432 | 1.959 | 2.805 | True |
| q4six | 13448 | 2.3189971 | 0.447 | 1.961 | 2.520 | True |

D — FAIL. 1/3 gates.

NLL reduction from pooled3 to q4six in book order [9.4e-05, 0.001428, -0.001877, 0.000564, -0.001359, 0.011583].

C — Quantization clipping may erase rare informative tokens. Pooling can lose signal even if the network has no extra independent functions.

U — Independent capacity and cross-corpus transfer.
