# C30 | Crossed address diagnosis

H — Correcting both addresses reduces macro NLL by >=.002 vs inferred addresses and by >=.002 vs corrected joint with true output address. Report both simple effects and interaction.

T — [1490011, 1490012, 1490013, 1490014, 1490015, 1490016]. Mean of seed timings in ms. All arms include the output correction. Maximum absolute logit discrepancy 0.

| mode | bytes | NLL | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---|
| joint | 13317 | 2.3510168 | 0.454 | 2.005 | 3.487 | True |
| widepair@4-group | 13392 | 2.3506658 | 0.605 | 3.279 | 4.826 | False |
| widepair@4-batch | 13392 | 2.3506658 | 0.531 | 2.137 | 2.979 | True |
| hidden | 13392 | 2.3499185 | 0.538 | 2.128 | 3.181 | False |
| output | 13392 | 2.3484553 | 0.556 | 2.164 | 3.384 | False |
| both | 13392 | 2.3484577 | 0.525 | 2.212 | 3.345 | False |
| joint-true | 13317 | 2.3489279 | 0.502 | 2.023 | 2.862 | False |
| identity | 13392 | 2.3519193 | 0.474 | 2.033 | 3.175 | False |

Targets per book [('frankenstein', 41888), ('holmes', 57312), ('moby', 123168)].

Mean NLL by book in the order above

joint 2.344700, 2.326115, 2.382236
widepair@4-batch 2.343856, 2.326195, 2.381946
hidden 2.342913, 2.325712, 2.381131
output 2.342294, 2.325026, 2.378045
both 2.341874, 2.325442, 2.378057
joint-true 2.343289, 2.325261, 2.378234
identity 2.345764, 2.327195, 2.382800

D — FAIL. 1/6 gates.

Mean reductions from inferred addresses. Hidden +0.000747, output +0.002210, both +0.002208, interaction -0.000750.

Gain advantage over joint with true output addresses +0.000470. Macro routing accuracy 67.84%.

C — The hidden code may be weak even when correctly addressed. The validation multiplier was chosen under inferred routing.

U — GPU, memory peaks, new corpora and unseen domains.
