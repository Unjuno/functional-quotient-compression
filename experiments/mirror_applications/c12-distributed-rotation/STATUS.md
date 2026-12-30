# C12 | Distributed rotation
H — Shared angle over eight adjacent planes beats single-plane rotation, scalar gain and unchanged wide by .002 test NLL each and trails continued full training by <=.03. Same bytes as gain.

T — [1310011, 1310012, 1310013]. INT8 storage, FP32 compute. Picks report individual test NLL and regret in nats against the best eligible test score. All other rows are means.

| updates | method | validation | test | bytes | ms or regret | Pareto |
|---|---|---:|---:|---:|---:|---|
| 600 | wide | 2.48787 | 2.51872 | 12640 | 1.692 | False |
| 600 | widegain | 2.48469 | 2.51525 | 12656 | 1.599 | True |
| 600 | widerotate | 2.48553 | 2.51681 | 12656 | 1.962 | False |
| 600 | wideall | 2.48563 | 2.51759 | 12656 | 2.199 | False |
| 600 | full | 2.43059 | 2.46058 | 12640 | 1.643 | True |
| 600 | pick 1310011 full | | 2.44341 | | regret 0.00000 | |
| 600 | pick 1310012 full | | 2.53981 | | regret 0.00000 | |
| 600 | pick 1310013 full | | 2.39851 | | regret 0.00000 | |

D — FAIL. 0/3 late gates. Mean test NLL of selected exports at 600 updates 2.460577.

C — Sharing angles forces unrelated directions to move together. Full continuation changes all weights and uses the same extra batches as coordinate tuning. The unchanged control gets no extra updates.

U — Near-convergence, longer contexts and hardware quantization.
