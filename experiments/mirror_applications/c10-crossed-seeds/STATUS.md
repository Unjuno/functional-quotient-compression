# C10 | Crossed seeds
H — At 600 updates widerotate beats widegain, wide and single by >=.005 test NLL each under 13000 bytes, no more bytes than widegain.

T — [11, 12, 13, 21, 22, 23, 31, 32, 33]. INT8 storage, FP32 compute. Picks report individual test NLL and regret in nats against the best eligible test score. All other rows are means.

| updates | method | validation | test | bytes | ms or regret | Pareto |
|---|---|---:|---:|---:|---:|---|
| 600 | wide | 2.46243 | 2.45351 | 12640 | 1.910 | True |
| 600 | widegain | 2.45937 | 2.45477 | 12656 | 1.852 | False |
| 600 | widerotate | 2.46385 | 2.45920 | 12656 | 2.498 | False |
| 600 | single | 2.44096 | 2.43755 | 12648 | 1.578 | True |
| 600 | pick 11 single | | 2.39447 | | regret 0.00000 | |
| 600 | pick 12 single | | 2.40122 | | regret 0.00000 | |
| 600 | pick 13 wide | | 2.41846 | | regret 0.00000 | |
| 600 | pick 21 widerotate | | 2.41231 | | regret 0.00330 | |
| 600 | pick 22 wide | | 2.40623 | | regret 0.00000 | |
| 600 | pick 23 widegain | | 2.41181 | | regret 0.00000 | |
| 600 | pick 31 widerotate | | 2.39930 | | regret 0.00000 | |
| 600 | pick 32 single | | 2.39196 | | regret 0.00000 | |
| 600 | pick 33 widegain | | 2.36999 | | regret 0.00000 | |

D — FAIL. 1/9 paired cells. Mean test NLL of selected exports at 600 updates 2.400638.

Rotation minus scalar gain in test nats per byte. Positive favors gain.

| initialization / batches | 1 | 2 | 3 |
|---|---:|---:|---:|
| 1 | +0.07333 | -0.08469 | +0.01677 |
| 2 | -0.08018 | +0.05136 | +0.02188 |
| 3 | -0.08845 | +0.00135 | +0.12851 |

Mean difference +0.004430. Observed sums of squares split into initialization 0.90%, batch stream 26.87% and remainder 72.22%.

C — With one observation per cell the remainder includes interactions and any numerical noise. Cells share initializations or batches and all use one test sample.

U — Near-convergence, longer contexts and hardware quantization.
