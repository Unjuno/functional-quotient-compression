# MA-1125

H (hypothesis) A four-coordinate phase basis improves supported and overall tail rankings at competitive cost.

T (facts) 75 CPU fits, fresh seeds 112501–112503. All variants ranked 128 queries per seed per graph, half with two-hop support. SHA256 split checks and 75 payload round trips passed. See RESULTS_CORE.csv for all runs. Means below, time in ms for warm query p95.

|Graph|Phase B|Phase MRR|Basis MRR|Phase / basis two-hop MRR|Phase / basis p95|PairRE MRR|
|---|---:|---:|---:|---:|---:|---:|
|FB15k-237|1222676|.00311|.06198|.00421 / .07832|3.735 / 1.376|.26852|
|ICEWS14|766800|.00387|.01152|.00719 / .02241|4.787 / 1.879|.02757|
|WN18RR|3327444|.00234|.00603|.00254 / .01182|7.347 / 3.047|.03369|

D (interpretation) NOT ESTABLISHED. The rank-four complex basis costs 128 B extra on each graph. No equal-or-smaller comparator clears the frozen failure threshold. PairRE wins quality on all three but takes longer than View. There is little practical storage saving from phase codes given the entity tables.

C (alternative) Direct RotatE also reaches only .00376, .00381 and .00179. The shared training budget and objective may undertrain phase scores independently of compression. Basis changes score geometry and has 32 extra floats. Timing includes contention.

U Native tuning, held-out relations, multi-hop reasoning and convergence remain unresolved. Fresh seeds sample overlapping test pools. The temporal graph excludes recurring pairs. No general capacity conclusion.
