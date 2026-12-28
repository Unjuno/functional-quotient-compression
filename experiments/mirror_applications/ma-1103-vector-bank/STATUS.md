# MA-1103 | FAIL

## H · Hypothesis
Post-composition rotation improves balanced NLL over scalar gain and native VB by .01 while remaining within .02 of independent rank one at lower bytes.

## T · Facts
Seeds 110301–110303, ten binary digit tasks. Mean held-image results across splits. CPU warm milliseconds for 540 images across ten tasks.

|Method|NLL|Balanced accuracy|Bytes|Warm ms|
|---|---:|---:|---:|---:|
|VB|.62778|.63186|74440|2.734|
|Gain|.62643|.62719|75720|2.606|
|View|.64381|.62192|75720|2.867|
|VeRA|5.82122|.49790|73224|2.930|
|Rank one|.49907|.75310|77704|2.725|
|Rank two|.38554|.78710|87944|2.546|

VB adds 4096 vector bytes, 320 index bytes and 2560 weight bytes. Gain and View each add 1280 bytes. Unit tests check top-two composition against masked softmax and the zero-coordinate identity.

## D · Interpretation
FAIL. Rank two clears the .75 mean floor. View saves 1984 bytes against rank one while losing .145 NLL. Native VB is cheaper and better on mean quality. No evidence for a rotation-specific advantage.

## C · Counter-hypothesis
Selectors and a trainable dictionary already change vector direction. Initial identity, sparse selector turnover and a common learning rate may limit the incremental benefit of angles. The third split accounts for most of the gap to VB.

## U · Limits
No convergence sweep, GPU serving data or external task replication. A trainable bank differs from the frozen source-only dictionary in MA-1102. Common causation is unconfirmed.
