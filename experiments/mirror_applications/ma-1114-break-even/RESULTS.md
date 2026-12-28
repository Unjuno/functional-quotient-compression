# MA-1114 | NOT ESTABLISHED

## H · Hypothesis
At ten tasks, shared diagonal gains with or without one private residual beat every eligible control in both families. Eligibility requires balanced NLL at most .02 above native and accuracy at most .01 below native.

## T · Facts
Seeds 111401–111403. The 684 measurements produce 228 seed means in runs/frontier.csv. Cheapest eligible bank at each tested count, including base and metadata. SVD2 is independent truncation, dense is joint projection.

|Tasks|Native B|Single winner|Single B|Union winner|Union B|
|---:|---:|---|---:|---|---:|
|1|71560|SVD2|69512|SVD2|69512|
|2|75656|SVD2|71560|SVD2|71560|
|4|83848|Dense 4|72072|SVD2|75656|
|6|92040|Dense 8|78728|Dense 8|78728|
|8|100232|SVD2|83848|SVD2|83848|
|10|108424|SVD2|87944|SVD2|87944|

At ten roles, native accuracy and NLL were .8058 and .3529 for single, .6916 and .5528 for union. SVD2 reached .8063 and .3531 for single, .6910 and .5536 for union. Both structured variants qualify only at one role, costing at least 69528 and 70552 bytes respectively. Even there SVD2 wins.

## D · Interpretation
NOT ESTABLISHED. Union native misses the .70 floor. Single shows a dense sharing crossover at four tested roles and reversal at eight. Union first favors dense at six and reverses at eight. Neither structured variant crosses below eligible controls. These are observed grid points, not continuous thresholds.

## C · Counter-hypothesis
With more diverse tasks the dense basis must widen to retain quality. At eight roles the smallest eligible dense width is 16 in both families versus eight at six. Order and task difficulty may influence the reversal.

## U · Limits
Descriptive fixed grid with no independent confirmation of the winning widths. Three orders per family and at most ten roles. CPU timings and throughput are in RESULTS_CORE.csv. No GPU throughput or scaling claim.
