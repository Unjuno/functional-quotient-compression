# C07 | Independent corpus and routing

H — The C06 gain gate replicates on an independent text and learned gain routing beats fixed alternating gain routing by .005 NLL.

T — Fresh seeds [1260011, 1260012, 1260013]. Alice UTF-8 bytes, same data and initialization schedule across methods. Means over seeds.

| method | flips | minority | NLL | bytes | batch ms | training s | Pareto |
|---|---:|---:|---:|---:|---:|---:|---|
| tie_32 | 0.00000 | 0.4381 | 2.514874 | 36288 | 2.6013 | 1.236 | False |
| tie_8 | 0.00208 | 0.4368 | 2.515121 | 12432 | 2.6756 | 1.236 | False |
| rotate_32 | 0.00000 | 0.4446 | 2.501287 | 36320 | 3.2626 | 1.596 | False |
| rotate_8 | 0.00403 | 0.4484 | 2.501474 | 12464 | 3.0569 | 1.596 | False |
| gain_32 | 0.00000 | 0.4253 | 2.499364 | 36320 | 2.6435 | 1.286 | False |
| gain_8 | 0.00226 | 0.4248 | 2.499653 | 12464 | 2.7910 | 1.286 | False |
| rank1_32 | 0.00000 | 0.3522 | 2.514936 | 36800 | 2.6850 | 1.406 | False |
| rank1_8 | 0.00218 | 0.3526 | 2.514636 | 12576 | 2.6310 | 1.406 | False |
| untied_32 | 0.00000 | 0.4209 | 2.479721 | 52672 | 2.5654 | 1.168 | True |
| untied_8 | 0.00321 | 0.4215 | 2.479684 | 16544 | 2.6108 | 1.168 | True |
| single_32 | 0.00000 | 0.0000 | 2.496932 | 36032 | 1.4455 | 0.712 | True |
| single_8 | 0.00000 | 0.0000 | 2.496935 | 12360 | 1.4910 | 0.712 | True |
| fixedtie_32 | 0.00000 | 0.5000 | 2.526416 | 36032 | 2.3292 | 1.017 | False |
| fixedtie_8 | 0.00000 | 0.5000 | 2.526161 | 12360 | 2.7079 | 1.017 | False |
| fixedgain_32 | 0.00000 | 0.5000 | 2.545348 | 36064 | 2.6314 | 1.101 | False |
| fixedgain_8 | 0.00000 | 0.5000 | 2.545324 | 12392 | 2.5615 | 1.101 | False |
| fixedrank1_32 | 0.00000 | 0.5000 | 2.537049 | 36544 | 2.8191 | 1.138 | False |
| fixedrank1_8 | 0.00000 | 0.5000 | 2.537455 | 12504 | 2.6710 | 1.138 | False |
| fixedrotate_32 | 0.00000 | 0.5000 | 2.530856 | 36064 | 3.6199 | 1.513 | False |
| fixedrotate_8 | 0.00000 | 0.5000 | 2.530902 | 12392 | 3.2725 | 1.513 | False |

INT8 gain minus tie, learned -0.015468, fixed 0.019163. Negative means improvement.

Gate wins 1/3.

D — FAIL at fixed training budget. Frontier membership depends on measured CPU latency.

C — Rotations have identical payload. The tied pool already routes according to layer-specific weights. Small differences can reflect training variability.

U — Routing stability, convergence, external corpora and larger models.
