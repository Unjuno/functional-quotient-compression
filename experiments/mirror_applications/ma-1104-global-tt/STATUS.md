# MA-1104 | FAIL

## H · Hypothesis
Rotations at task, layer and Q/V addresses improve balanced NLL by .01 over TT4 and equal-byte gain, stay within .02 of independent, hypernetwork and TT5, and cost fewer bytes than TT5.

## T · Facts
Seeds 110401–110403. Two-block width-16 vision transformer, four binary tasks, 100 matched adaptation steps. Means over seeds. Warm CPU time covers 2160 task-image pairs.

|Method|Balanced NLL|Balanced accuracy|Total B|Adapter B|Warm ms|
|---|---:|---:|---:|---:|---:|
|Independent rank one|.58410|.71188|22020|2048|22.28|
|Hypernetwork|.68243|.55220|21508|1536|26.00|
|TT4|.66995|.59697|21572|1600|24.69|
|TT5|.64183|.61499|22372|2400|21.27|
|Gain|.66693|.60007|21700|1728|24.11|
|View|.66685|.60545|21700|1728|22.00|

## D · Interpretation
FAIL. Independent mean clears .70. View improves NLL by .000085 over gain and loses to gain on two splits. It saves 320 bytes versus independent at a .08275 NLL penalty. Independent also beats TT5 on quality and storage. No speed inference from these timings.

## C · Counter-hypothesis
A zero final core initially blocks gradients to earlier TT cores. Short optimization could favor shallower private factors. Scalar gain captures nearly all the mean improvement over TT4.

## U · Limits
No rank adaptation, convergence check or transfer to language. Adjacent-pair rotations also missed the matched gain criterion in MA-1103. Different bases and tasks leave a common mechanism uncertain. Next isolate private residual rank and retention instead of adding rotations.
