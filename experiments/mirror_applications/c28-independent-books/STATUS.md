# C28 | Independent books

H — At 32 mixed windows batched pair gain beats corrected joint by .002 macro NLL at <=1.20x latency, at most 80 additional bytes, and matches grouped logits within 1e-5.

T — [1470011, 1470012, 1470013, 1470014, 1470015, 1470016]. Mean of seed timings in ms. All arms include the output correction. Maximum absolute logit discrepancy 0.

| mode | bytes | NLL | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---|
| joint | 13317 | 2.3382024 | 0.487 | 2.014 | 3.372 | True |
| widepair@4-group | 13392 | 2.3379381 | 0.648 | 3.471 | 5.472 | False |
| widepair@4-batch | 13392 | 2.3379381 | 0.603 | 2.162 | 3.197 | True |
| wideprex@4-group | 13392 | 2.3385726 | 0.609 | 3.141 | 5.110 | False |
| wideprex@4-batch | 13392 | 2.3385726 | 0.538 | 2.137 | 3.557 | False |

Targets per book [('frankenstein', 41888), ('holmes', 57312), ('moby', 123168)].

Mean NLL by book in the order above

joint 2.329718, 2.313077, 2.371812
widepair@4-batch 2.329908, 2.312536, 2.371370
wideprex@4-batch 2.329626, 2.313665, 2.372427

D — FAIL. 0/6 gates.

widepair@4-batch paired improvements -0.004188, +0.000920, +0.001710, +0.001770, +0.001729, -0.000356. Leave-one-out mean range -0.000037 to +0.001155.

wideprex@4-batch paired improvements -0.003460, -0.000017, -0.000191, +0.000973, +0.000733, -0.000260. Leave-one-out mean range -0.000639 to +0.000248.

C — Training and validation variation may outweigh incremental code gains.

U — GPU, memory peaks, new corpora and unseen domains.
