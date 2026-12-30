# C08 | Budget sweep
H — At 600 updates, INT8 gain beats tie and single by .005 test NLL, trails untied by <=.03 at <=80% bytes and is within .005 of the validation-selected model under 13000 bytes.

T — [1270011, 1270012, 1270013]. INT8 storage, FP32 compute. Picks report individual test NLL and regret in nats against the best eligible test score. All other rows are means.

| updates | method | validation | test | bytes | ms or regret | Pareto |
|---|---|---:|---:|---:|---:|---|
| 50 | tie | 3.12464 | 3.16619 | 12720 | 2.899 | True |
| 50 | rotate | 3.13628 | 3.18097 | 12752 | 3.748 | False |
| 50 | gain | 3.12571 | 3.16638 | 12752 | 2.802 | True |
| 50 | rank1 | 3.12999 | 3.17163 | 12864 | 3.590 | False |
| 50 | untied | 3.11195 | 3.15030 | 16832 | 3.241 | True |
| 50 | single | 3.15399 | 3.20073 | 12648 | 1.683 | True |
| 50 | pick 1270011 gain | | 3.19801 | | regret 0.00000 | |
| 50 | pick 1270012 tie | | 3.12107 | | regret 0.00000 | |
| 50 | pick 1270013 rank1 | | 3.12868 | | regret 0.00000 | |
| 200 | tie | 2.63698 | 2.65558 | 12720 | 3.330 | True |
| 200 | rotate | 2.66226 | 2.69205 | 12752 | 6.221 | False |
| 200 | gain | 2.64508 | 2.66320 | 12752 | 4.783 | False |
| 200 | rank1 | 2.63999 | 2.65843 | 12864 | 4.599 | False |
| 200 | untied | 2.59930 | 2.61674 | 16832 | 4.655 | True |
| 200 | single | 2.77994 | 2.80869 | 12648 | 2.836 | True |
| 200 | pick 1270011 tie | | 2.66326 | | regret 0.00000 | |
| 200 | pick 1270012 tie | | 2.62980 | | regret 0.00000 | |
| 200 | pick 1270013 rank1 | | 2.60676 | | regret 0.00000 | |
| 600 | tie | 2.38568 | 2.37911 | 12720 | 5.127 | True |
| 600 | rotate | 2.36890 | 2.37361 | 12752 | 3.964 | False |
| 600 | gain | 2.36057 | 2.36953 | 12752 | 3.274 | True |
| 600 | rank1 | 2.42970 | 2.42309 | 12864 | 2.721 | True |
| 600 | untied | 2.34075 | 2.34151 | 16832 | 2.650 | True |
| 600 | single | 2.46373 | 2.45481 | 12648 | 1.670 | True |
| 600 | pick 1270011 gain | | 2.38692 | | regret 0.00000 | |
| 600 | pick 1270012 gain | | 2.37700 | | regret 0.00525 | |
| 600 | pick 1270013 rotate | | 2.31962 | | regret 0.00000 | |

D — FAIL. 0/3 late gates. Mean test NLL of selected exports at 600 updates 2.361178.

C — Model selection can amplify sampling variation. Simple dense prediction avoids dispatch overhead.

U — Near-convergence, longer contexts and hardware quantization.
