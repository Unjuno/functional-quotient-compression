# MA-1105 | FAIL

## H · Hypothesis
One private direction per task plus a recalibrated evolving basis stays within .02 NLL of independent rank four, changes at most 1% of old predictions, saves bytes and beats independent truncation by .01 NLL.

## T · Facts
Seeds 110501–110503. Ten sequential digit roles. Mean final metrics, old sign flips relative to each arrival, full file sizes and sum of ten serialized files per seed. Common pre-arrival parity NLL 6.9528.

|Method|Balanced NLL|Accuracy|Flips %|Final B|Rewritten B|
|---|---:|---:|---:|---:|---:|
|Native|.34182|.8132|0|108424|899920|
|Rank one|.86722|.7655|0|77704|730960|
|Rank two|.34173|.8148|0|87944|787280|
|Fixed|.90406|.7414|0|89992|807760|
|Drift|3.38334|.6652|26.838|89992|807760|
|Shared|.36992|.7816|7.545|89992|807760|
|Private one|.35000|.8137|1.461|100232|864080|
|Private two|.34188|.8132|.089|110472|920400|

All evolving methods require an additional 32768 writable covariance bytes. Private one averaged 7.12 ms warm versus 7.65 ms for independent rank two. Timing is descriptive.

## D · Interpretation
FAIL. Reprojection reduces drift and one private rank recovers most accuracy. It misses the flip limit and costs 12288 more inference bytes than independent rank two. Two private directions meet retention but exceed native storage even before covariance.

## C · Counter-hypothesis
Near rank-two native updates make independent truncation especially competitive. Rotating the basis can change old predictions even if new tasks are fit well. Fixed basis preserves poor initial approximations, so zero flips alone is insufficient.

## U · Limits
Common training images, different labels, no strict class-incremental data stream. No transfer claim for untrained roles. Rewrites are codec output volume, not physical device writes. Test larger or more heterogeneous update ranks separately.
