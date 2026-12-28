# MA-1122 | FAIL

## H · Hypothesis
Four angles per edge type improve filtered MRR over product, gain and no propagation by .01, retain full and basis performance within .01, and use fewer bytes than full and basis.

## T · Facts
Seeds 112201–112203. Respective training edges 1362, 1289 and 1226. Held facts 230, 303 and 366. Mean filtered scores, mean full serialized bytes and CPU million candidates per second.

|Method|MRR|Head|Tail|Hits@10|Bytes|M/s|
|---|---:|---:|---:|---:|---:|---:|
|None|.61194|.60991|.61396|.95762|7488|343.73|
|Product|.62158|.62176|.62140|.97050|12389|38.50|
|Full|.64672|.64727|.64617|.98185|67685|9.26|
|Basis|.60438|.60634|.60242|.96678|16341|8.79|
|Gain|.54164|.54014|.54313|.97739|13269|35.17|
|View|.53284|.52817|.53750|.97996|13269|19.96|

Mean propagation uses 330837 matrix MACs plus composition, aggregation and degree normalization. No neighbors subsampled.

## D · Interpretation
FAIL. View saves 80.4% versus full but trails product by .08874 MRR and costs 880 extra bytes. Even the no-message model ranks better on each split. High Hits@10 does not imply good early ranks among fourteen entities.

## C · Counter-hypothesis
Reusing trained decoder relations for product messages may help train propagation. Rotation may need a different optimization schedule. A symmetric decoder and repeated entity biases also limit interpretation.

## U · Limits
One small transductive graph. No convergence, sampled graph or static precomputed node-state comparison. Storage refers to the measured full propagation implementation.
