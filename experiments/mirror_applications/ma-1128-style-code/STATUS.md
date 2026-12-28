# MA-1128

H (hypothesis) Subtracting the source-device code from the target code reduces unseen transfer error beyond ordinary conditioning.

T (facts) 44 training and 16 held scene IDs, 120 distinct JPEG hashes. Seeds 112801–112803. Each direction excluded from its training objective. Mean CIE76 by direction, lower is better.

|Method|iPhone to Pixel|Pixel to iPhone|Bytes|
|---|---:|---:|---:|
|Signed|8.167|8.006|1068|
|Target only|9.313|9.730|1068|
|Independent|8.489|8.226|1100|
|Identity|9.611|9.611|128|
|RGB offset|7.689|7.567|140|

D (interpretation) FAIL. Signed beats equal-sized target only. Offset achieves 22.77 dB vs 22.41 for signed, and 1.7–2.4 vs 12.1–14.7 microseconds per pooled image. This is the second local failure against a simple baseline, with a distinct cause from MA-1131 where spatial interpolation dominated.

C (alternative) With two devices the negative mean of the observed reverse shift already predicts the missing direction. Pooling suppresses local style differences and registration errors can mask them.

U Independent devices, native MetaISP, calibrated color, skin, LPIPS and high-resolution rendering untested. Three seeds share one scene split. IDs and hashes do not exclude near duplicates.
