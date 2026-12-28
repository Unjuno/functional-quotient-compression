# MA-1118 | FAIL

## H · Hypothesis
Geographic rotations retain TuckER4 MRR within .01 at lower bytes and beat gain, additive and TuckER2 by .01.

## T · Facts
Seeds 111801–111803. Held facts 717, 802 and 736. Relations with zero remaining train positives 1, 4 and 3. Means of split filtered MRR and million CPU candidate scores per second.

|Method|Overall|Head|Tail|Hits@10|Bytes|M/s|
|---|---:|---:|---:|---:|---:|---:|
|TuckER4|.57030|.55873|.58188|.98123|7920|235.79|
|TuckER2|.53525|.53610|.53439|.98333|5432|308.35|
|Gain|.53914|.54000|.53827|.98175|7526|77.44|
|Additive|.58651|.57345|.59956|.98338|7526|75.62|
|View|.53767|.53850|.53685|.98329|7526|50.51|
|ComplEx|.56312|.56337|.56286|.96849|6464|81.65|

## D · Interpretation
FAIL. View saves 394 bytes over TuckER4 but loses .03263 MRR. Matched additive beats View on all three splits. Additive exceeds TuckER4 by .01621 on average but trails it on the second split and scores more slowly.

## C · Counter-hypothesis
Additive context can supply an independent regional prior even when relation coefficients are weak. The second split accounts for most of its advantage over rotation (.5639 versus .4382). A region prior may be sufficient.

## U · Limits
Names proxy relation families. Overlapping splits, no unseen-entity encoder, no convergence study. A rotation-specific transfer gain remains unsupported.
