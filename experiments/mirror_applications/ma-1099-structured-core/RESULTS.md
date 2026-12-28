# MA-1099 | FAIL

## H · Hypothesis
G24 retains dense core and rank-four accuracy within one point while beating diagonal by a point and avoiding cheaper ties. Separately, fixed output directions with private input weights recover utility at reduced storage.

## T · Facts
Seeds 109901, 109902 and 109903. Parity MLP with one adapted matrix. Mean balanced accuracy over tasks 6–9 then splits. All ten roles charged. Timing covers the whole bank in ms. See README.md for MACs, samples and training.

|Method|100 steps|200 steps|Balanced NLL|Bank bytes|Code bytes per task|Cold|Warm|
|---|---:|---:|---:|---:|---:|---:|---:|
|rank4|0.80146|0.84297|0.2834|108552|4096|1.126|2.552|
|rank1|0.76623|0.82129|0.3283|77832|1024|1.243|2.225|
|rank2|0.82377|0.85164|0.2775|88072|2048|0.412|2.145|
|out|0.61111|0.71165|0.4688|78856|1024|0.660|2.208|
|in|0.61126|0.62221|1.6686|78856|1024|0.975|2.478|
|diag|0.49793|0.49891|3.2762|76424|64|2.025|2.589|
|g8|0.51971|0.51813|2.7215|77064|128|1.021|2.080|
|g24|0.53415|0.56890|0.8731|78344|256|1.510|2.340|
|dense|0.61463|0.72543|0.5851|80904|512|0.561|2.282|
|vera|0.53255|0.57753|2.3964|73352|576|0.926|2.291|

Output sharing minus input sharing at equal bytes by split, in percentage points
+2.50 / +4.56 / +19.77

## D · Interpretation
Primary FAIL. Mean rank-four accuracy 0.84297. G24 minus dense -0.15654, G24 minus rank four -0.27408. Secondary numerical criterion met = False. Output sharing minus rank four -0.13133. Compare independent rank one as a cheaper alternative.

## C · Counter-hypothesis
The scalar parity output may induce shared output directions. A fixed optimizer and zero initial gains can slow angle learning. Seed-sensitive independent fits limit the interpretation of rank four as a ceiling.

## U · Limits
Three reused-corpus splits, no writer holdout, no convergence guarantee. Rank-four sources cost extra training. No language transfer, speed superiority or capacity claim. The one-sided comparison does not isolate Mirror-specific behavior.
