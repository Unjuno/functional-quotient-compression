# C44 | Allocation controls

H — Weighted beats frequency-only, unweighted error, random and uniform Q4 by .0005 macro NLL each at identical bytes, improves >=4 books vs Q4 and <=1.2x Q4 B32 time.

T — [1630011, 1630012, 1630013]. Uniform mean over six books. CPU ms. All arms use the same checkpoint per seed.

| mode | bytes | NLL | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---|
| frequency | 13448 | 2.3088368 | 0.388 | 1.877 | 2.712 | False |
| error | 13448 | 2.3105637 | 0.394 | 1.862 | 3.005 | False |
| soft6 | 13802 | 2.3093525 | 0.391 | 1.882 | 4.386 | False |
| q4six | 13448 | 2.3092017 | 0.393 | 1.869 | 3.807 | False |
| mixed | 13448 | 2.3106917 | 0.386 | 1.898 | 2.674 | False |
| random | 13448 | 2.3100760 | 0.392 | 1.869 | 2.813 | False |
| weighted | 13448 | 2.3087162 | 0.391 | 1.857 | 2.398 | True |

D — FAIL. 0/3 gates.

NLL reduction from q4six to weighted in book order [0.00031, -0.000939, 0.002856, 0.001574, -0.000664, -0.000223].

Weighted log-score MSE [('q4six', 0.05415805), ('mixed', 0.05650781), ('random', 0.05666147), ('frequency', 0.05182036), ('error', 0.05580459), ('weighted', 0.05105293)].

C — Quantization clipping may erase rare informative tokens. Variance can prioritize rare characters with little impact on average likelihood.

U — Independent capacity and cross-corpus transfer.
