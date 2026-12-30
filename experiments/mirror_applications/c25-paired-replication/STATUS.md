# C25 | Six paired seeds

H — At 32 mixed windows each batched code beats corrected joint by .002 macro NLL at <=1.20x latency, at most 80 additional bytes, and matches grouped logits within 1e-5.

T — [1440011, 1440012, 1440013, 1440014, 1440015, 1440016]. Mean of seed timings in ms. All arms include the output correction. Maximum absolute logit discrepancy 0.

| mode | bytes | NLL | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---|
| joint | 13091 | 2.3856421 | 0.437 | 1.932 | 2.753 | True |
| widepair@4-group | 13166 | 2.3844766 | 0.583 | 3.081 | 4.526 | False |
| widepair@4-batch | 13166 | 2.3844766 | 0.502 | 2.010 | 2.895 | False |
| wideprex@4-group | 13166 | 2.3833133 | 0.522 | 2.902 | 4.127 | False |
| wideprex@4-batch | 13166 | 2.3833133 | 0.489 | 1.958 | 2.697 | True |

D — FAIL. 3/6 gates.

widepair@4-batch paired improvements +0.002116, -0.001116, +0.004190, +0.004935, +0.004770, -0.007903. Leave-one-out mean range +0.000412 to +0.002979.

wideprex@4-batch paired improvements +0.003833, -0.005077, +0.001756, +0.003082, +0.007454, +0.002925. Leave-one-out mean range +0.001304 to +0.003810.

C — Training trajectory and test window variation may outweigh incremental code gains.

U — GPU, memory peaks, new corpora and unseen domains.
