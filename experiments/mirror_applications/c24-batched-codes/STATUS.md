# C24 | Mixed batches

H — At batch 32, vectorized gain is >=15% lower median time than grouped and <=1.20x corrected joint, beats corrected joint by .002 NLL. Both code families match grouped logits within 1e-5 and identical bytes.

T — [1430011, 1430012, 1430013]. Mean of seed timings in ms. All arms include the output correction. Maximum absolute logit discrepancy 0.

| mode | bytes | NLL | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---|
| joint | 13091 | 2.3662213 | 0.504 | 2.226 | 4.167 | True |
| widepair@4-group | 13166 | 2.3661612 | 0.669 | 3.750 | 7.014 | False |
| widepair@4-batch | 13166 | 2.3661612 | 0.581 | 2.276 | 4.255 | False |
| wideprex@4-group | 13166 | 2.3642510 | 0.576 | 3.532 | 6.482 | False |
| wideprex@4-batch | 13166 | 2.3642510 | 0.520 | 2.245 | 4.408 | True |

D — FAIL. 1/3 gates.

C — Grouping has Python overhead and small matrix kernels. Speed differences may change with compiled dispatch.

U — GPU, memory peaks, new corpora and unseen domains.
