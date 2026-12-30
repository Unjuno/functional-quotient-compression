# C13 | Private plane budget
H — At 32 private floats independent angles beat pair gains, four-float shared angles, scalar gains and unchanged wide by .002 test NLL each and trail full by <=.03. Same bytes as pair gains.

T — [1320011, 1320012, 1320013]. INT8 storage, FP32 compute. Picks report individual test NLL and regret in nats against the best eligible test score. All other rows are means.

| updates | method | validation | test | bytes | ms or regret | Pareto |
|---|---|---:|---:|---:|---:|---|
| 600 | wide | 2.50550 | 2.51469 | 12640 | 1.744 | True |
| 600 | widegain | 2.50424 | 2.51342 | 12656 | 1.872 | True |
| 600 | wideall | 2.50393 | 2.51277 | 12656 | 2.364 | False |
| 600 | widepair | 2.49801 | 2.50729 | 12768 | 2.543 | False |
| 600 | wideangles | 2.49792 | 2.50784 | 12768 | 3.065 | False |
| 600 | full | 2.45093 | 2.45452 | 12640 | 2.334 | True |
| 600 | pick 1320011 full | | 2.52928 | | regret 0.00000 | |
| 600 | pick 1320012 full | | 2.37840 | | regret 0.00000 | |
| 600 | pick 1320013 full | | 2.45589 | | regret 0.00000 | |

D — FAIL. 0/3 late gates. Mean test NLL of selected exports at 600 updates 2.454523.

C — Independent angles still preserve each pair norm, whereas gains can adjust it. Full continuation changes all weights and uses the same extra batches as coordinate tuning. The unchanged control gets no extra updates.

U — Near-convergence, longer contexts and hardware quantization.
