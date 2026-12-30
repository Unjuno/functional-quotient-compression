# C19 | Code precision

H — Both Q4 pair gains and Q4 input vectors add <=80 bytes vs joint, lose <=.001 macro NLL vs own FP32, beat joint and randomized Q4 gain by .002, trail full by <=.03 and show >=.002 wrong-code penalty per domain.

T — [1380011, 1380012, 1380013]. Deployment costs cover three domains. Positive swap penalties mean the correct domain performed better.

| model | bytes | Alice | Pride | Shakespeare | mean NLL | swap Alice | swap Pride | swap Shakespeare | CPU ms | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| joint | 12776 | 2.32609 | 2.41138 | 2.51649 | 2.41799 | +0.00000 | +0.00000 | +0.00000 | 1.563 | True |
| widepair | 13176 | 2.32063 | 2.40816 | 2.50751 | 2.41210 | +0.01347 | +0.01160 | +0.02717 | 1.634 | False |
| widepair@8 | 12899 | 2.32066 | 2.40815 | 2.50750 | 2.41210 | +0.01346 | +0.01162 | +0.02719 | 1.635 | False |
| widepair@4 | 12851 | 2.32033 | 2.40801 | 2.50692 | 2.41175 | +0.01369 | +0.01149 | +0.02832 | 1.667 | False |
| widepair@2 | 12827 | 2.32390 | 2.40875 | 2.51437 | 2.41568 | +0.00757 | +0.00869 | +0.02102 | 1.630 | False |
| wideprex | 13176 | 2.31841 | 2.40796 | 2.50460 | 2.41032 | +0.01760 | +0.01165 | +0.04480 | 1.550 | True |
| wideprex@8 | 12899 | 2.31840 | 2.40798 | 2.50460 | 2.41033 | +0.01764 | +0.01165 | +0.04482 | 1.601 | True |
| wideprex@4 | 12851 | 2.31873 | 2.40785 | 2.50526 | 2.41061 | +0.01717 | +0.01171 | +0.04403 | 1.566 | True |
| wideprex@2 | 12827 | 2.32216 | 2.40743 | 2.51216 | 2.41392 | +0.01231 | +0.01059 | +0.03344 | 1.615 | True |
| widerand | 13176 | 2.32332 | 2.40956 | 2.51410 | 2.41566 | -0.00000 | -0.00002 | -0.00126 | 1.658 | False |
| widerand@8 | 12899 | 2.32332 | 2.40956 | 2.51409 | 2.41566 | -0.00000 | -0.00002 | -0.00126 | 1.606 | False |
| widerand@4 | 12851 | 2.32328 | 2.40960 | 2.51403 | 2.41564 | +0.00010 | -0.00014 | -0.00115 | 1.610 | False |
| widerand@2 | 12827 | 2.32377 | 2.41090 | 2.51562 | 2.41676 | +0.00065 | -0.00033 | -0.00235 | 1.659 | False |
| full | 38230 | 2.33469 | 2.44251 | 2.51599 | 2.43106 | +0.19000 | +0.13125 | +0.27386 | 1.596 | False |

D — FAIL. 1/3 complete gates.

C — A shared model can infer the book from local context. Additive shifts may recover the same advantage at identical cost in bytes.

U — Held-out works, unknown addresses, and near convergence.
