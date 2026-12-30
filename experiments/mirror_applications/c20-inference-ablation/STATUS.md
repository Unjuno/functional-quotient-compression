# C20 | Inference ablations

H — For both gain and input vector, correct Q4 improves macro NLL by >=.002 vs each of stripped same backbone, pooled Q4, independently trained joint and wrong codes. At most 80 extra bytes over joint and within .03 of full.

T — [1390011, 1390012, 1390013]. Deployment costs cover three domains. Positive swap penalties mean the correct domain performed better.

| model | bytes | Alice | Pride | Shakespeare | mean NLL | swap Alice | swap Pride | swap Shakespeare | CPU ms | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| joint | 12776 | 2.26638 | 2.34171 | 2.45817 | 2.35542 | +0.00000 | +0.00000 | +0.00000 | 1.781 | True |
| full | 38230 | 2.27290 | 2.35302 | 2.43291 | 2.35294 | +0.20018 | +0.12023 | +0.24842 | 1.964 | False |
| widerand@4 | 12851 | 2.26969 | 2.34526 | 2.45878 | 2.35791 | -0.00109 | -0.00106 | +0.00198 | 2.034 | False |
| widepair@4 | 12851 | 2.26156 | 2.33619 | 2.45145 | 2.34974 | +0.01987 | +0.01954 | +0.04247 | 1.847 | True |
| widepair-off | 12776 | 2.26759 | 2.34294 | 2.46781 | 2.35945 | +0.00000 | +0.00000 | +0.00000 | 1.782 | False |
| widepair-mean | 12803 | 2.26675 | 2.34187 | 2.47098 | 2.35987 | +0.00000 | +0.00000 | +0.00000 | 1.901 | False |
| wideprex@4 | 12851 | 2.26502 | 2.33943 | 2.45388 | 2.35278 | +0.01205 | +0.01567 | +0.03096 | 1.861 | False |
| wideprex-off | 12776 | 2.26915 | 2.34622 | 2.46813 | 2.36117 | +0.00000 | +0.00000 | +0.00000 | 1.901 | False |
| wideprex-mean | 12803 | 2.26748 | 2.34426 | 2.46745 | 2.35973 | +0.00000 | +0.00000 | +0.00000 | 1.842 | False |

D — PROMISING. 2/3 complete gates.

C — A shared model can infer the book from local context. Additive shifts may recover the same advantage at identical cost in bytes.

U — Held-out works, unknown addresses, and near convergence.
