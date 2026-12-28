# MA-758 · FAIL

H (hypothesis) — Normalized signed precomposition preserves four-control quality at lower cost than independent adapters and beats native linear fusion.

T (fact) — Freeze 1e8cef3a. Seeds 75801–03. MA-756 digit split. 400 base and 400 adaptation updates. Three tests and 147 reload checks.

D (fact) — Four simultaneous conditions, mean across seeds.

|Method|Bytes|Matrix MACs|MSE|Control MSE|CPU µs|
|---|---:|---:|---:|---:|---:|
|Bank|49824|12288|.032419|.030488|1.455|
|Gains|37664|12288|.034858|.032275|1.215|
|Fused gains|37664|10752|.034858|.032275|1.200|
|Mean|37536|9216|.035007|.032387|.973|
|Native spatial|38560|9216|.034640|.032211|1.327|
|Concatenation|43680|10752|.033973|.031900|1.944|
|Mirror|38560|9216|.034648|.032157|1.313|

Mirror adds 256 input multiplications plus normalization and summation. The native gain fusion passed equality checks on all 21 condition sets across seeds. Pair MSE .035474 Mirror vs .033590 independent.

D (interpretation) — FAIL. Mirror reduces matrix operations by 25% but exceeds independent MSE by .002229. Native spatial mixing is nearly tied. Shared output fusion saves 1536 MACs with no material prediction change.

C (counter-hypothesis) — Combining distinct maps before projection limits condition-specific features. The concatenated projection recovers some quality.

U — One noise level and single-step digits. No native pretrained diffusion or end-to-end sampling claim. Future tests should retain input projections and compare fused output kernels.
