# MA-1108 | FAIL

## H · Hypothesis
Canonical routing identifies at least 60% of query tasks, never switches under gauge changes and beats both raw and principal NLL by .01 at lower bytes than principal.

## T · Facts
Seeds 110801–110803. Ten independently refit tasks per split. Mean balanced scores. Switch counts over 150 perturbation comparisons.

|Method|NLL|Accuracy|Same digit|Entropy bits|Switches|Bytes|
|---|---:|---:|---:|---:|---:|---:|
|Native|.4016|.7874|—|—|—|87944|
|Principal|.5872|.7019|—|—|—|395944|
|Canonical|.7045|.6801|23/30|3.055|0|88034|
|Raw|2.8921|.5585|3/30|2.722|112|88034|
|Random|4.6742|.5374|2/30|2.538|—|88034|

Warm CPU times for canonical and native were 5.29 and 6.10 ms. The table test initially compared missing CSV fields to literal None. Corrected the verifier to compare empty fields, without changing results.

## D · Interpretation
FAIL. Canonical routing is stable and improves task identification over raw factors, but loses .1173 NLL to the dense principal span. Even perfect route compression cannot remove the full source bank cost. Here the bank plus routes costs 90 bytes more than native.

## C · Counter-hypothesis
The same digit identity can require different directions across independent fits. A single projected scalar may be insufficient even with correct identification. Multiple principal components improve fidelity at high storage cost.

## U · Limits
Three splits from one corpus, shared parity pretraining, no unseen task families. Empirical route entropy is descriptive. Actual payload uses one byte per route. No warm speed or capacity claim.
