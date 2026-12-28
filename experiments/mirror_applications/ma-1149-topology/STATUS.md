# MA-1149 · PROMISING for descriptor gate only

H (hypothesis) — A compact room code and image paths beat distance and raw geometry on DRR while preserving decay and clarity.

T (fact) — Frozen 8d33fc71. BUT 19_06. Leave out E112, D105 and L212 in folds 114901–03 respectively. 96 training and 32 held pairs each. Seven controls/variants. Three tests, 21 reload checks.

D (fact) — Mean absolute errors and CPU microseconds per query.

|Model|B|DRR dB|RT60 s|C50 dB|µs|
|---|---:|---:|---:|---:|---:|
|Constant|15|4.293|.274|2.972|.17|
|Distance|27|4.365|.164|3.061|.71|
|Raw|211|5.078|.124|2.896|1.88|
|Nonlinear|443|7.022|.107|3.736|4.52|
|Paths|123|3.531|.141|2.498|2.74|
|Float|187|3.544|.133|2.533|3.28|
|Mirror|167|3.544|.133|2.533|4.53|

D (interpretation) — PROMISING by frozen gate. Packing saves 20 bytes at an observed time cost. D105 DRR worsens from 2.204 to 2.803 dB against distance. Paths alone perform better on average DRR and clarity at lower bytes and runtime.

C (counter-hypothesis) — Image distances explain the gain. Material flags may proxy room identity. L212 floor spelling lino misses the linoleum rule. Paths to Mirror RT60 improvement (.009 s) is mostly D105.

U — No evidence of Mirror specificity, native TA-RIR parity, full waveform quality, independent capacity or complex topology transfer. Three correlated folds and one timing session limit inference.
