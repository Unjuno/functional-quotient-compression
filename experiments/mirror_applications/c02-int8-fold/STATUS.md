# C02 | Folding after quantization
H — Folded INT8 depth rotations reduce NLL by .005 over INT8 tying, stay within .01 of independent INT8, save 15% payload vs independent and run no slower than explicit rotation.

T — [1210011, 1210012, 1210013]. Same training budget as C01 with new seeds and test interval. Means across seeds.

| method | NLL | bytes | resident parameters B | batch ms | one-time fold ms | Pareto |
|---|---:|---:|---:|---:|---:|---|
| fold32 | 2.605247 | 24976 | 31104 | 1.9246 | 2.4032 | False |
| fold8 | 2.605961 | 8064 | 31104 | 1.8726 | 1.8051 | False |
| independent32 | 2.588301 | 33152 | 31104 | 2.0679 | 0.0000 | True |
| independent8 | 2.588793 | 10104 | 31104 | 2.0238 | 0.0000 | True |
| rank1 FP32 | 2.614037 | 25216 | 23168 | 1.9510 | 0.0000 | False |
| rank1 INT8 | 2.614178 | 8128 | 23168 | 1.9815 | 0.0000 | False |
| rotate32 | 2.605247 | 24976 | 22928 | 2.5047 | 0.0000 | False |
| rotate8 | 2.605962 | 8064 | 22928 | 2.6072 | 0.0000 | False |
| tie32 | 2.604786 | 24960 | 22912 | 1.6093 | 0.0000 | True |
| tie8 | 2.605007 | 8048 | 22912 | 1.6451 | 0.0000 | True |

Maximum last-logit discrepancy 1.90735e-06. Gate wins 1/3.

D — FAIL for fixed-budget character prediction.

C — Ordinary quantization also compresses independent weights. Folding expands shared weights into separate matrices, exchanging memory for speed.

U — Quantized execution kernels, convergence and sequence scaling.
