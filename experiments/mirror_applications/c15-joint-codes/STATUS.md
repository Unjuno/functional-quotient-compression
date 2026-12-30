# C15 | Jointly trained codes

H — Two independent domain angle codes improve mean NLL by .002 over pair gains and continued joint training, beat swapped codes by .002 in each domain, trail full by <=.03 and cost <=60% of two exports.

T — [1340011, 1340012, 1340013]. Deployment costs cover both domains. Positive swap penalties mean the correct domain performed better.

| model | bytes | Alice | Pride | mean NLL | swap Alice | swap Pride | CPU ms | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| wide | 12731 | 2.41979 | 2.51993 | 2.46986 | +0.00000 | +0.00000 | 1.603 | True |
| widepair | 12999 | 2.33672 | 2.43050 | 2.38361 | +0.00314 | +0.01530 | 1.767 | True |
| wideangles | 13001 | 2.33820 | 2.43288 | 2.38554 | +0.00612 | +0.01577 | 2.162 | False |
| full | 25427 | 2.33614 | 2.44379 | 2.38997 | +0.10689 | +0.07133 | 1.610 | False |
| joint | 12732 | 2.33713 | 2.43550 | 2.38631 | +0.00000 | +0.00000 | 1.601 | True |

D — FAIL. 0/3 complete gates.

C — A shared model can infer the book from local context. Gain calibration can encode domain differences without rotations.

U — More domains, held-out works, unknown addresses, and near convergence.
