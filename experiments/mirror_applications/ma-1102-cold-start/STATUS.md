# MA-1102 | FAIL

## H · Hypothesis
Six paired gains beat the source principal span and random pairing by .01 balanced NLL and stay within .02 of rank one at lower incremental cost.

## T · Facts
Seeds 110201–110203. Digits 0–5 only in source stages. Four target tasks, sixteen shots per digit. Mean test metrics and CPU time across seeds.

|Method|NLL|Balanced accuracy|Four tasks B|Additional B|Warm ms|
|---|---:|---:|---:|---:|---:|
|Base|4.4645|.5008|67464|0|.608|
|Rank one|.2452|.9214|71560|1024|1.939|
|Rank two|.2503|.9289|75656|2048|1.574|
|Principal span|3.0299|.5142|264264|48|1.510|
|Random|4.3814|.5011|67656|48|1.416|
|View|3.3816|.5121|73800|48|1.495|
|Dense|2.2811|.5428|74760|288|1.454|

## D · Interpretation
FAIL. Rank two clears the .70 floor. View beats random but misses principal span and rank one. The 6144-byte basis exceeds savings on four tasks by 2240 bytes. At fixed code sizes the arithmetic crossover with rank one would occur at seven tasks. No additional tasks or equivalent quality demonstrated.

## C · Counter-hypothesis
The disjoint digit shift may require new input directions. Fixed learning rates also induce different update magnitudes across bases. The larger dense code partially improves loss yet leaves a large gap.

## U · Limits
No convergence sweep, language transfer or continual retention test. Timings include input indexing and are descriptive. See README.md for accounting.
