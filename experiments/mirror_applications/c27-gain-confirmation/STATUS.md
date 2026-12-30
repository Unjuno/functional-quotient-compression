# C27 | Gain confirmation

H — At 32 mixed windows batched pair gain beats corrected joint by .002 macro NLL at <=1.20x latency, at most 80 additional bytes, and matches grouped logits within 1e-5.

T — [1460011, 1460012, 1460013, 1460014, 1460015, 1460016]. Mean of seed timings in ms. All arms include the output correction. Maximum absolute logit discrepancy 0.

| mode | bytes | NLL | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---|
| joint | 13091 | 2.3762821 | 0.468 | 1.927 | 3.039 | True |
| widepair@4-group | 13166 | 2.3734925 | 0.600 | 3.168 | 4.526 | False |
| widepair@4-batch | 13166 | 2.3734925 | 0.541 | 2.113 | 3.299 | True |
| wideprex@4-group | 13166 | 2.3735819 | 0.592 | 2.993 | 4.558 | False |
| wideprex@4-batch | 13166 | 2.3735819 | 0.525 | 1.988 | 2.979 | True |

Targets per book [('alice', 14848), ('pride', 73536), ('shake', 111264)].

Mean NLL by book in the order above

joint 2.289165, 2.381058, 2.458623
widepair@4-batch 2.285591, 2.379003, 2.455883
wideprex@4-batch 2.285824, 2.379093, 2.455828

D — PROMISING. 4/6 gates.

widepair@4-batch paired improvements +0.003618, +0.005173, +0.004969, -0.000577, +0.002400, +0.001154. Leave-one-out mean range +0.002313 to +0.003463.

wideprex@4-batch paired improvements +0.002021, +0.005316, +0.002537, +0.000275, +0.005619, +0.000433. Leave-one-out mean range +0.002116 to +0.003185.

C — Training and validation variation may outweigh incremental code gains.

U — GPU, memory peaks, new corpora and unseen domains.
