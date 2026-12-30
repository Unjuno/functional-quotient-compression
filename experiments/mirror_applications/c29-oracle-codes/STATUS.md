# C29 | Routing diagnosis

H — Correct book gain addresses recover >=.002 macro NLL vs inferred addresses and beat corrected joint by >=.002 with identical gain backbone and output correction.

T — [1480011, 1480012, 1480013, 1480014, 1480015, 1480016]. Mean of seed timings in ms. All arms include the output correction. Maximum absolute logit discrepancy 0.

| mode | bytes | NLL | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---|
| joint | 13317 | 2.3580377 | 0.494 | 2.017 | 3.057 | True |
| widepair@4-group | 13392 | 2.3581071 | 0.636 | 3.244 | 4.686 | False |
| widepair@4-batch | 13392 | 2.3581071 | 0.547 | 2.151 | 3.089 | False |
| oracle | 13392 | 2.3572743 | 0.557 | 2.172 | 2.926 | False |
| wrong1 | 13392 | 2.3601415 | 0.532 | 2.155 | 3.342 | False |
| wrong2 | 13392 | 2.3598751 | 0.524 | 2.098 | 3.218 | False |
| identity | 13392 | 2.3588699 | 0.484 | 2.000 | 2.889 | False |

Targets per book [('frankenstein', 41888), ('holmes', 57312), ('moby', 123168)].

Mean NLL by book in the order above

joint 2.348708, 2.333896, 2.391509
widepair@4-batch 2.348419, 2.334048, 2.391855
oracle 2.347700, 2.333525, 2.390599
identity 2.349757, 2.334479, 2.392374
wrong1 2.351466, 2.335306, 2.393652
wrong2 2.350233, 2.335546, 2.393846

D — FAIL. 0/6 gates.

Book classification accuracy [0.8430099288622538, 0.6257211963335673, 0.5470685114463171], macro 67.19%.

Paired NLL recovered by oracle [0.000509, 0.001138, 0.000938, 0.000733, 0.000667, 0.001012].

C — The hidden code may be weak even when correctly addressed. Output correction still depends on inferred labels.

U — GPU, memory peaks, new corpora and unseen domains.
