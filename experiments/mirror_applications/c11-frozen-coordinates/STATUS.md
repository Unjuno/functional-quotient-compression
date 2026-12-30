# C11 | Frozen calibration
H — Frozen rotation beats unmodified shared and equal-byte gain by .002 NLL each and is within .03 of continued full training.

T — [1300011, 1300012, 1300013]. INT8 storage, FP32 compute. Picks report individual test NLL and regret in nats against the best eligible test score. All other rows are means.

| updates | method | validation | test | bytes | ms or regret | Pareto |
|---|---|---:|---:|---:|---:|---|
| 600 | wide | 2.50119 | 2.51306 | 12640 | 1.634 | False |
| 600 | widegain | 2.50009 | 2.51176 | 12656 | 1.661 | False |
| 600 | widerotate | 2.50014 | 2.51187 | 12656 | 1.969 | False |
| 600 | full | 2.45088 | 2.46379 | 12640 | 1.616 | True |
| 600 | pick 1300011 full | | 2.46145 | | regret 0.00000 | |
| 600 | pick 1300012 full | | 2.50642 | | regret 0.00000 | |
| 600 | pick 1300013 full | | 2.42351 | | regret 0.00000 | |

D — FAIL. 0/3 late gates. Mean test NLL of selected exports at 600 updates 2.463794.

C — A single plane may miss useful directions. Full continuation changes all weights and uses the same extra batches as coordinate tuning. The unchanged control gets no extra updates.

U — Near-convergence, longer contexts and hardware quantization.
