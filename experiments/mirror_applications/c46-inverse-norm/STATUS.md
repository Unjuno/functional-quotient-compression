# C46 | Inverse norm replication

H — Low INT8 embedding norm allocation saves >=15 bytes vs frequency with NLL at most .0005 higher than frequency and .001 higher than weighted and B32 <=1.2x frequency. Additionally outperform static at equal bytes by .0002 NLL.

T — [1650011, 1650012, 1650013]. Uniform mean over six books. CPU ms. All arms use the same checkpoint per seed.

| mode | bytes | NLL | B1 | B32 | B32 P95 | load | overlap of 49 (-1 for Q4) | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| frequency | 13448 | 2.3373512 | 0.418 | 1.999 | 2.564 | 1.964 | 49.0 | False |
| implicit | 13433 | 2.3395610 | 0.411 | 1.977 | 2.499 | 1.909 | 4.3 | False |
| inverse | 13433 | 2.3382365 | 0.416 | 1.969 | 2.470 | 1.978 | 32.7 | False |
| q4six | 13448 | 2.3379238 | 0.437 | 1.960 | 2.445 | 1.450 | -1.0 | True |
| static | 13433 | 2.3380317 | 0.423 | 1.949 | 2.693 | 1.879 | 35.0 | True |
| weighted | 13448 | 2.3371530 | 0.412 | 1.975 | 2.548 | 1.729 | 42.7 | True |

D — FAIL. 1/3 gates.

Fact — NLL difference inverse minus frequency by book [0.003505, 3.9e-05, 0.000555, 0.001903, 0.00013, -0.00082].

C — Embedding norm may reflect contextual diversity instead of frequency. Static character classes could explain any benefit.

U — Independent capacity and cross-corpus transfer.
