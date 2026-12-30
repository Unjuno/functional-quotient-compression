# C17 | Three domains

H — Each of gain, bias and rotation beats joint and balanced random gain by .002 macro NLL, has >=.002 mean wrong-code penalty per domain, trails separate models by <=.03 and costs <=40% of their bytes.

T — [1360011, 1360012, 1360013]. Deployment costs cover three domains. Positive swap penalties mean the correct domain performed better.

| model | bytes | Alice | Pride | Shakespeare | mean NLL | swap Alice | swap Pride | swap Shakespeare | CPU ms | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| joint | 12776 | 2.26986 | 2.36317 | 2.44426 | 2.35910 | +0.00000 | +0.00000 | +0.00000 | 1.843 | True |
| widepair | 13176 | 2.25613 | 2.35621 | 2.43738 | 2.34991 | +0.02615 | +0.01752 | +0.03350 | 1.777 | True |
| widebias | 13176 | 2.25863 | 2.35394 | 2.43972 | 2.35076 | +0.02700 | +0.02256 | +0.02933 | 1.695 | True |
| widerand | 13176 | 2.27064 | 2.36122 | 2.44424 | 2.35870 | -0.00241 | +0.00341 | -0.00135 | 1.859 | False |
| wideangles | 13178 | 2.26202 | 2.35614 | 2.43674 | 2.35164 | +0.02197 | +0.02223 | +0.03193 | 2.491 | False |
| full | 38230 | 2.26202 | 2.37828 | 2.43721 | 2.35917 | +0.18345 | +0.13113 | +0.26773 | 1.850 | False |

D — PROMISING. 3/3 complete gates.

C — A shared model can infer the book from local context. Additive shifts may recover the same advantage at identical cost in bytes.

U — Held-out works, unknown addresses, and near convergence.
