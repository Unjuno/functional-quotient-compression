# C05 | Learned routing

H — Layer and expert Givens views beat both hard tying and per-expert gains by .005 NLL and stay within .02 of untied at <=65% bytes with minority route share >=.1 in each layer.

T — Fresh seeds [1240011, 1240012, 1240013]. Tiny Shakespeare, same data and initialization schedule across methods. Means over seeds.

| method | minority | NLL | bytes | batch ms | training s | Pareto |
|---|---:|---:|---:|---:|---:|---|
| tie | 0.4376 | 2.648055 | 35456 | 2.7255 | 1.363 | False |
| rotate | 0.3789 | 2.648661 | 35488 | 3.5154 | 1.789 | False |
| gain | 0.3907 | 2.622429 | 35488 | 2.6594 | 1.872 | True |
| rank1 | 0.4116 | 2.623055 | 35968 | 2.6721 | 1.311 | False |
| untied | 0.4174 | 2.597811 | 51840 | 2.6727 | 1.239 | True |
| single | 0.0000 | 2.640396 | 35200 | 1.5140 | 0.751 | True |

Gate wins 0/3.

D — FAIL at fixed training budget. Frontier membership depends on measured CPU latency.

C — Scalar gains have identical payload. The tied pool already routes according to layer-specific weights. Small differences can reflect training variability.

U — Routing stability, convergence, external corpora and larger models.
