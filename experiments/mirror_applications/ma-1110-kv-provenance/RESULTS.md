# MA-1110 | NOT ESTABLISHED

## H · Hypothesis
Lazy query and output transforms preserve specialist logits at every layer and reduce storage and switch time versus a shared latent cache.

## T · Facts
Seeds 111001–111003. Four agents, 128 common prefix tokens, 64 alternating probes per seed. Maximum absolute logit error across all probes. Mean seed p95 in microseconds and random-target NLL.

|Method|Error|Cache B|Total B|p95|NLL|
|---|---:|---:|---:|---:|---:|
|Native|0|525182|624458|466.90|4.0226|
|Neutral latent|.3500|164976|264252|780.28|4.0111|
|Full View|.3500|131964|231240|235.61|4.0111|
|First layer View|1.33e-15|328818|428094|271.06|4.0226|
|Wrong prefix|.3625|525182|624458|274.15|4.0207|

## D · Interpretation
NOT ESTABLISHED for fused GPU serving. All-layer CPU exactness fails. Hybrid removes 37.4% of serialized cache and 31.4% of total payload at numerical precision. Full View agrees with neutral latent within 1.34e-15, yet both miss native outputs.

## C · Counter-hypothesis and diagnostic
The relative hidden discrepancy averaged zero at layer one input and .1165 at layer two input. Neutralizing the first-layer adapter on development restores exactness of both full sharing paths. This implicates upstream state divergence. Matching only token IDs is insufficient.

## U · Limits
No CUDA device or fused LRAgent comparison. The neutral latent analogue lacks specialist trajectory recovery. Random labels cannot measure useful language quality. Fixed order CPU p95 is noisy. No deployment speed claim.
