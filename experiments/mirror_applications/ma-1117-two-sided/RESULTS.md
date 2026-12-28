# MA-1117 | FAIL

## H · Hypothesis
Separate region-conditioned head and tail gains on a shared basis retain PairRE within .01 overall and .02 for many-to-many, exceed both scalar controls by .01 and reduce payload bytes.

## T · Facts
Seeds 111701–111703, respectively 202, 222 and 217 held facts. Each contributes two filtered queries. Means of split MRR and million CPU scores per second.

|Method|Overall|1:N|N:1|N:N|Hits@10|Bytes|M/s|
|---|---:|---:|---:|---:|---:|---:|---:|
|PairRE|.62843|.60375|.58856|.64772|.98038|9984|23.56|
|Scalar|.61585|.59638|.57413|.63718|.98531|10030|25.59|
|Vector|.62796|.57733|.60714|.65244|.97681|10510|19.08|
|Basis|.59625|.61880|.65697|.60083|.98915|5728|18.92|
|Gate|.59623|.66991|.61301|.60167|.98607|5774|18.78|
|View|.60897|.75275|.64810|.61107|.98686|6254|19.85|
|RotatE|.51767|.55391|.51366|.52284|.97982|4704|.53|

## D · Interpretation
FAIL. View saves 37.4% versus PairRE but falls .01946 short overall and .03665 on many-to-many. It beats the basis gate by .01274 overall but loses to native scalar. The one-to-many improvement over PairRE appears in all three splits.

## C · Post-hoc sensitivity
Nine payload hashes matched on replay. One-to-many support was only 20, 24 and 30 queries. Book export relations account for 10, 12 and 12 respectively. Excluding both exportbooks and relexportbooks yields View versus PairRE .767/.600, .713/.701 and .573/.491. The direction persists, though the second gap nearly vanishes. Relation composition and the small sample may explain the pattern.

## U · Limits
Overlapping data, training-dependent fanout labels, no independent replication. These subgroup effects do not establish general superiority. Next test a different shared core and separate entity holdouts.
