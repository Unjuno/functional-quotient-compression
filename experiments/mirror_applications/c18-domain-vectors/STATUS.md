# C18 | Domain vectors

H — Pair gain beats both 16-channel FFN input and output domain vectors, joint and shuffled gains by .002 macro NLL each, has >=.002 wrong-code penalty per domain, trails full by <=.03 and costs <=40% of full.

T — [1370011, 1370012, 1370013]. Deployment costs cover three domains. Positive swap penalties mean the correct domain performed better.

| model | bytes | Alice | Pride | Shakespeare | mean NLL | swap Alice | swap Pride | swap Shakespeare | CPU ms | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| joint | 12776 | 2.29654 | 2.40228 | 2.51208 | 2.40363 | +0.00000 | +0.00000 | +0.00000 | 1.568 | True |
| widepair | 13176 | 2.29068 | 2.39745 | 2.50583 | 2.39799 | +0.01865 | +0.01633 | +0.02851 | 1.696 | True |
| wideprex | 13176 | 2.29211 | 2.39674 | 2.50591 | 2.39825 | +0.01075 | +0.01483 | +0.02570 | 1.611 | True |
| widepost | 13176 | 2.29317 | 2.39954 | 2.50676 | 2.39982 | +0.01325 | +0.01436 | +0.02671 | 1.631 | False |
| widerand | 13176 | 2.29591 | 2.40164 | 2.51126 | 2.40294 | +0.00214 | -0.00068 | +0.00112 | 1.699 | False |
| full | 38230 | 2.30168 | 2.40691 | 2.49546 | 2.40135 | +0.18310 | +0.13353 | +0.28513 | 1.586 | True |

D — FAIL. 1/3 complete gates.

C — A shared model can infer the book from local context. Additive shifts may recover the same advantage at identical cost in bytes.

U — Held-out works, unknown addresses, and near convergence.
