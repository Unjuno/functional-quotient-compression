# C14 | Two-book retention

H — Two independent domain angle codes improve mean NLL by .002 over pair gains and continued joint training, beat swapped codes by .002 in each domain, trail full by <=.03 and cost <=60% of two exports.

T — [1330011, 1330012, 1330013]. Deployment costs cover both domains. Positive swap penalties mean the correct domain performed better.

| model | bytes | Alice | Pride | mean NLL | swap Alice | swap Pride | CPU ms | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| wide | 12731 | 2.36016 | 2.46621 | 2.41319 | +0.00000 | +0.00000 | 1.655 | True |
| widepair | 12999 | 2.35055 | 2.45882 | 2.40469 | +0.00755 | +0.00813 | 1.942 | False |
| wideangles | 13001 | 2.35092 | 2.45822 | 2.40457 | +0.01115 | +0.00793 | 2.514 | False |
| full | 25427 | 2.30429 | 2.40790 | 2.35609 | +0.08693 | +0.08938 | 1.812 | True |
| joint | 12732 | 2.30609 | 2.41729 | 2.36169 | +0.00000 | +0.00000 | 1.840 | True |

D — FAIL. 0/3 complete gates.

C — A shared model can infer the book from local context. Gain calibration can encode domain differences without rotations.

U — More domains, held-out works, unknown addresses, and near convergence.
