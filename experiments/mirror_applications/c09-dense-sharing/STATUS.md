# C09 | Shared dense width
H — At 600 steps widerotate reduces test NLL by >=.005 vs each of wide, widegain, single, gain and tie under 13000 bytes with median batch time no higher than routed gain. Wide shares one 128-hidden FFN, widegain uses two layer scalars and widerotate uses two layer angles.

T — [1280011, 1280012, 1280013]. INT8 storage, FP32 compute. Picks report individual test NLL and regret in nats against the best eligible test score. All other rows are means.

| updates | method | validation | test | bytes | ms or regret | Pareto |
|---|---|---:|---:|---:|---:|---|
| 50 | single | 3.14319 | 3.19363 | 12648 | 1.621 | True |
| 50 | tie | 3.10834 | 3.15021 | 12720 | 2.827 | True |
| 50 | gain | 3.13588 | 3.17993 | 12752 | 3.243 | False |
| 50 | wide | 3.12907 | 3.17322 | 12640 | 1.927 | True |
| 50 | widegain | 3.13035 | 3.17514 | 12656 | 1.933 | False |
| 50 | widerotate | 3.13072 | 3.17742 | 12656 | 2.497 | False |
| 50 | pick 1280011 widerotate | | 3.18251 | | regret 0.00000 | |
| 50 | pick 1280012 tie | | 3.14346 | | regret 0.00000 | |
| 50 | pick 1280013 wide | | 3.12515 | | regret 0.00058 | |
| 200 | single | 2.71945 | 2.75435 | 12648 | 1.623 | True |
| 200 | tie | 2.66584 | 2.69114 | 12720 | 2.545 | True |
| 200 | gain | 2.70966 | 2.73985 | 12752 | 3.654 | False |
| 200 | wide | 2.91683 | 2.94677 | 12640 | 1.673 | True |
| 200 | widegain | 2.75463 | 2.78714 | 12656 | 1.774 | False |
| 200 | widerotate | 2.77709 | 2.80198 | 12656 | 2.772 | False |
| 200 | pick 1280011 gain | | 2.66215 | | regret 0.00270 | |
| 200 | pick 1280012 single | | 2.73363 | | regret 0.00000 | |
| 200 | pick 1280013 wide | | 2.64150 | | regret 0.00000 | |
| 600 | single | 2.38862 | 2.40316 | 12648 | 1.469 | True |
| 600 | tie | 2.39269 | 2.39444 | 12720 | 2.979 | True |
| 600 | gain | 2.38850 | 2.39324 | 12752 | 2.593 | True |
| 600 | wide | 2.47306 | 2.48159 | 12640 | 1.726 | True |
| 600 | widegain | 2.42036 | 2.42966 | 12656 | 1.729 | False |
| 600 | widerotate | 2.47746 | 2.49171 | 12656 | 2.046 | False |
| 600 | pick 1280011 widegain | | 2.36042 | | regret 0.00000 | |
| 600 | pick 1280012 single | | 2.34758 | | regret 0.00000 | |
| 600 | pick 1280013 gain | | 2.34540 | | regret 0.00394 | |

D — FAIL. 0/3 late gates. Mean test NLL of selected exports at 600 updates 2.351136.

C — Seed sensitivity may outweigh the effects of coordinates. Wide variants double FFN MACs relative to routed experts. Equal-byte gains control for coordinate cost.

U — Near-convergence, longer contexts and hardware quantization.
