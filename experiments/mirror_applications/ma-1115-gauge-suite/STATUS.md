# MA-1115 | PROMISING numerical diagnostic

## H · Hypothesis
Two product-derived common bases preserve numerical ranks, projector and output errors within 1e-6, and storage-quality verdicts through GL condition one million in float64.

## T · Facts
Seeds 111501–111503. Eight tasks, three draws per nonidentity condition. Verdict requires relative Frobenius error at most .25 and fewer bytes than the original factors. Maximum absolute output drift through condition one million and count of eligibility changes across 36 transformed banks per method.

|Method|Float64 B|Max drift|Changes|
|---|---:|---:|---:|
|Native|16640|3.52e-9|0|
|Oracle SVD2|8448|3.41e-9|0|
|Raw factor average|4864|33.44|4|
|Joint SVD|4864|2.07e-9|0|
|Projector consensus|4864|2.06e-9|0|

Worst primary projector drift 5.95e-11. All masked ranks recovered in double. At condition 1e8 the maximum output drift across native and product bases reached 4.27e-7. CPU timings are in RESULTS_CORE.csv.

## D · Interpretation
PROMISING for the double precision audit only. Raw averaging can change eligibility with identical mathematical updates. The test does not establish a Mirror advantage.

## C · Counter-hypothesis and post-hoc analysis
A fixed relative cutoff of 1e-8 falls below float32 machine epsilon. Even identity misclassified 20 of 24 ranks. In runs/stress.csv, using 32 times float32 epsilon removed all identity rank errors but left 53 of 72 wrong at condition 10000. Promoting already rounded inputs to double for multiplication restored those ranks at 10000, yet maximum probe error remained .00872. Correct rank selection cannot undo all input rounding.

## U · Limits
Shared directions were planted. No natural task, optimizer, exact arithmetic or general conditioning guarantee. Stress diagnostics did not alter the decision gate.
