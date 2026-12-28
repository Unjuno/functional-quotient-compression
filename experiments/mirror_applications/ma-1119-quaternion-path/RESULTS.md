# MA-1119 | FAIL

## H · Hypothesis
An intermediate learned quaternion rotation improves filtered MRR by .01 over native, gain, RotatE and last-only at both lengths and exceeds reverse order.

## T · Facts
Seeds 111901–111903. Each length has 128 training and 64 held sequences per seed. Mean seed MRR, sigmoid RMSE and million CPU scores per second.

|Method|2 MRR|3 MRR|2 RMSE|3 RMSE|Bytes|2 M/s|3 M/s|
|---|---:|---:|---:|---:|---:|---:|---:|
|Native|.3831|.3888|.6928|.6643|6464|26.06|29.72|
|Reverse|.4080|.4024|.6930|.6655|6464|33.72|22.57|
|Last|.5367|.5169|.4281|.4243|6464|44.41|40.97|
|Gain|.3845|.4175|.6866|.6774|6684|26.60|24.22|
|View|.4045|.4021|.6681|.6849|6684|25.14|20.52|
|RotatE|.4221|.4002|.4561|.4308|4704|.60|.67|

## D · Interpretation
FAIL. View improves over native but misses reverse order and last-only at both lengths. The scalar gate also wins at three hops. No evidence for order-sensitive generalization.

## C · Post-hoc diagnostic
Random filtered MRR expectations averaged .3601 and .3834. Ranking destinations by incoming frequency under the final relation alone reaches .6555 and .6514. Strong destination preferences and filtering can reward ignoring most of the sequence. This control was added after scoring and leaves the verdict unchanged.

## U · Limits
Single natural graph, known edges and overlapping splits. No proof of compositional reasoning or unseen edge recovery. A harder evaluation should match destination frequencies and compare paths sharing a final relation.
