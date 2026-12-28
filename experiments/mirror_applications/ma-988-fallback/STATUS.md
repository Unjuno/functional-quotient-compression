# MA-988

H (hypothesis) A shared rank-two bank with causal private fallback reaches 99% of local gated rate using less storage and under half of always-private feedback.

T (fact) Seeds 98801–03, 16 sites, 64 fit and 1024 held channels per site, primary unexpected probability .1 and correlation .95.

|method|bytes|mean bits|net sum rate|decision us|
|---|---:|---:|---:|---:|
|local|1152|0|49.355|.0005|
|shared|512|0|49.359|.0128|
|always|192|32|42.257|1.186|
|local gated|1216|4.218|51.822|.235|
|grid|528|1.603|51.036|.218|
|Mirror|576|4.218|51.826|.218|

D (interpretation) PROMISING. Trigger rate 10.06%. Mirror beats grid by 1.55% with higher feedback and storage. Rare-channel gross rate matches gated local in each seed. At .5 correlation the grid advantage gap narrows to .328 aggregate. At .5 unexpected probability and .95 correlation feedback rises to 17.07 bits, above half always-private.

C (hypothesis) The generator puts normal sites in exactly two dimensions. Ordinary truncated SVD and identical private gating explain the gain. No unique View claim.

U (unknown) Higher rank, noisy feedback, measured channel traces and multi-user interference.
