# C26 | Fixed target grids

H — At 32 mixed windows each batched code beats corrected joint by .002 macro NLL at <=1.20x latency, at most 80 additional bytes, and matches grouped logits within 1e-5.

T — [1450011, 1450012, 1450013, 1450014, 1450015, 1450016]. Mean of seed timings in ms. All arms include the output correction. Maximum absolute logit discrepancy 0.

| mode | bytes | NLL | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---|
| joint | 13091 | 2.3968561 | 0.445 | 1.928 | 2.569 | True |
| widepair@4-group | 13166 | 2.3930963 | 0.596 | 3.148 | 4.719 | False |
| widepair@4-batch | 13166 | 2.3930963 | 0.503 | 2.060 | 2.882 | True |
| wideprex@4-group | 13166 | 2.3957183 | 0.543 | 2.895 | 4.677 | False |
| wideprex@4-batch | 13166 | 2.3957183 | 0.484 | 1.959 | 2.696 | True |

Targets per book [('alice', 14848), ('pride', 73536), ('shake', 111264)].

Mean NLL by book in the order above

joint 2.310589, 2.404587, 2.475393
widepair@4-batch 2.306424, 2.402309, 2.470556
wideprex@4-batch 2.309456, 2.405368, 2.472331

D — FAIL. 2/6 gates.

widepair@4-batch paired improvements +0.003136, +0.003750, +0.003349, +0.006454, +0.002447, +0.003424. Leave-one-out mean range +0.003221 to +0.004022.

wideprex@4-batch paired improvements +0.001941, +0.003830, -0.001140, +0.001389, -0.002233, +0.003038. Leave-one-out mean range +0.000599 to +0.001812.

C — Training and validation variation may outweigh incremental code gains.

U — GPU, memory peaks, new corpora and unseen domains.
