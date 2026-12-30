# C45 | Implicit allocation

H — High INT8 embedding norm allocation saves >=15 bytes vs frequency with NLL at most .0005 higher than frequency and .001 higher than weighted and B32 <=1.2x frequency.

T — [1640011, 1640012, 1640013]. Uniform mean over six books. CPU ms. All arms use the same checkpoint per seed.

| mode | bytes | NLL | B1 | B32 | B32 P95 | load | overlap of 49 (-1 for Q4) | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| frequency | 13448 | 2.2957364 | 0.407 | 1.867 | 2.376 | 2.617 | 49.0 | True |
| implicit | 13433 | 2.2977872 | 0.410 | 1.860 | 2.247 | 1.671 | 4.0 | False |
| inverse | 13433 | 2.2960438 | 0.422 | 1.857 | 2.331 | 1.978 | 33.3 | True |
| q4six | 13448 | 2.2962303 | 0.403 | 1.872 | 2.388 | 2.209 | -1.0 | False |
| static | 13433 | 2.2967096 | 0.401 | 1.881 | 2.464 | 1.730 | 35.0 | False |
| weighted | 13448 | 2.2955369 | 0.404 | 1.873 | 2.496 | 2.412 | 43.3 | True |

D — FAIL. 0/3 gates.

Fact — NLL difference implicit minus frequency by book [0.00464, 0.002568, 0.002405, -1.7e-05, 0.002135, 0.000574].

C — Embedding norm may reflect contextual diversity instead of frequency. Static character classes could explain any benefit.

U — Independent capacity and cross-corpus transfer.
