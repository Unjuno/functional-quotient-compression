# C16 | Gain specificity

H — Pair gains beat joint, pair shifts and shuffled gains by .002 mean test NLL each, swap penalty >=.002 for both books, trail full by <=.03 and use <=60% of full bytes.

T — [1350011, 1350012, 1350013]. Deployment costs cover both domains. Positive swap penalties mean the correct domain performed better.

| model | bytes | Alice | Pride | mean NLL | swap Alice | swap Pride | CPU ms | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| joint | 12732 | 2.33825 | 2.43846 | 2.38835 | +0.00000 | +0.00000 | 1.592 | True |
| widepair | 12999 | 2.33393 | 2.43867 | 2.38630 | +0.01361 | +0.00365 | 1.702 | True |
| widebias | 12999 | 2.33401 | 2.43719 | 2.38560 | +0.01298 | +0.00714 | 1.761 | True |
| widerand | 12999 | 2.33920 | 2.43790 | 2.38855 | -0.00198 | +0.00113 | 1.795 | False |
| wideangles | 13001 | 2.33231 | 2.43584 | 2.38407 | +0.01176 | +0.00834 | 2.299 | True |
| full | 25427 | 2.36144 | 2.45597 | 2.40871 | +0.09229 | +0.10125 | 1.664 | False |

D — FAIL. 0/3 complete gates.

C — A shared model can infer the book from local context. Additive shifts may recover the same advantage at identical cost in bytes.

U — More domains, held-out works, unknown addresses, and near convergence.
