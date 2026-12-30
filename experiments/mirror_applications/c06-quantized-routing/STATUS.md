# C06 | Quantized routing

H — Quantized gains beat quantized hard tying and rotation by .005 NLL each, stay within .03 of untied INT8 and .005 of FP32 gains at <=80% untied INT8 bytes with minority route share >=.1.

T — Fresh seeds [1250011, 1250012, 1250013]. Tiny Shakespeare, same data and initialization schedule across methods. Means over seeds.

| method | flips | minority | NLL | bytes | batch ms | training s | Pareto |
|---|---:|---:|---:|---:|---:|---:|---|
| tie_32 | 0.00000 | 0.3676 | 2.684865 | 35456 | 2.4177 | 1.176 | False |
| tie_8 | 0.00244 | 0.3694 | 2.684445 | 12224 | 2.4984 | 1.176 | False |
| rotate_32 | 0.00000 | 0.4047 | 2.705358 | 35488 | 2.9008 | 1.537 | False |
| rotate_8 | 0.00334 | 0.4078 | 2.705640 | 12256 | 2.9812 | 1.537 | False |
| gain_32 | 0.00000 | 0.4041 | 2.659480 | 35488 | 2.5156 | 1.198 | False |
| gain_8 | 0.00234 | 0.4047 | 2.659785 | 12256 | 2.5833 | 1.198 | True |
| rank1_32 | 0.00000 | 0.3905 | 2.649661 | 35968 | 2.4955 | 1.196 | False |
| rank1_8 | 0.00315 | 0.3920 | 2.649703 | 12368 | 2.5720 | 1.196 | True |
| untied_32 | 0.00000 | 0.4302 | 2.644744 | 51840 | 2.3632 | 1.115 | True |
| untied_8 | 0.00297 | 0.4277 | 2.644948 | 16336 | 2.4499 | 1.115 | True |
| single_32 | 0.00000 | 0.0000 | 2.677178 | 35200 | 1.3075 | 0.684 | True |
| single_8 | 0.00000 | 0.0000 | 2.677237 | 12152 | 1.3413 | 0.684 | True |

Gate wins 2/3.

D — PROMISING at fixed training budget. Frontier membership depends on measured CPU latency.

C — Rotations have identical payload. The tied pool already routes according to layer-specific weights. Small differences can reflect training variability.

U — Routing stability, convergence, external corpora and larger models.
