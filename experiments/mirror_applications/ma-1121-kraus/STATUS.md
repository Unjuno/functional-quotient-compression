# MA-1121 | FAIL

## H · Hypothesis
Four shared operators preserve independent rank-four MRR within .01 overall and for high fanout, beat uniform by .01 and reduce serialized bytes without losing to cheaper native controls.

## T · Facts
Nations, seeds 112101–112103. Training maximum tail count above the 7.5 quartile cutoff selects 214 of 402 test queries. Seed means, complete file bytes and CPU million candidate scores per second.

|Method|MRR|High|Other|Hits@1|Hits@10|Bytes|M/s|
|---|---:|---:|---:|---:|---:|---:|---:|
|Independent 1|.54279|.55818|.52527|.33748|.96600|16576|152.60|
|Independent 2|.61545|.63294|.59553|.41128|.98590|30656|110.71|
|Independent 4|.60853|.62291|.59217|.40547|.98010|58816|83.23|
|Uniform 4|.54205|.56504|.51588|.35240|.97512|3520|196.24|
|Shared 2|.51833|.52245|.51366|.31758|.97927|3448|136.06|
|Shared 4|.56183|.59486|.52424|.37479|.97512|4400|199.58|
|Shared 8|.57928|.61048|.54377|.38723|.97927|6304|157.39|
|RotatE|.53002|.52508|.53565|.28027|.98507|4704|.64|

Maximum completeness error 5.97e-7 or less after reload. Development passed the numerical quality and cost gate. All three cumulative fresh evaluations missed.

## D · Interpretation
FAIL. Shared four saves 92.5% versus independent four but loses .04670 overall and .02805 on high fanout. It improves .01978 over uniform at 880 additional bytes. Relative to RotatE it gains .03181 overall at 304 fewer bytes, but loses on the lower fanout panel and Hits@10. Independent two beats independent four in both storage and mean MRR.

## C · Counter-hypothesis
The uniform scorer already obtains .54205 without any relation parameters. Entity structure may drive much of the result. RotatE uses a different representation and scoring kernel. Timing comparisons include implementation differences.

## U · Limits
Single small graph, unseen triples within fitted types. No zero-shot types or independent corpus replication. Fixed optimization budget and restricted real channels. No capacity claim.
