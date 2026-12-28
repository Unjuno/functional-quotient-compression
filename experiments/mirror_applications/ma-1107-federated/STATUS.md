# MA-1107 | NOT ESTABLISHED

## H · Hypothesis
Diagonal consensus plus one private rank improves balanced NLL over dense consensus and private alone by .01, stays within .02 of local and saves server storage.

## T · Facts
Seeds 110701–110703. Six clients per seed, ranks 1, 2 and 4 each twice. Shared upload volume 17408 bytes. Five invertible refactorizations per seed caused zero flips and maximum reconstructed update drift 1.69e-13.

|Method|Balanced accuracy|NLL|Server B|Return B|
|---|---:|---:|---:|---:|
|Local|.5524|.6847|81928|17408|
|Mean|.5011|.8306|81928|17408|
|Dense|.5158|.8717|72456|28416|
|Diagonal|.5169|.9249|71880|27840|
|Private|.5407|2.0797|73736|9216|
|View|.5337|.7398|78024|33984|

CPU warm time summed over clients averaged .483 ms for View and .486 ms for local. Individual packet sizes and client losses are in RESULTS_CORE.csv.

## D · Interpretation
NOT ESTABLISHED. Local mean misses .70. View saves 3904 server bytes but requires 16576 extra return bytes relative to returning local factors. It misses the local NLL tolerance.

## C · Counter-hypothesis
Frozen parity features and a small partition may prevent learning the threshold task. Sharing a dictionary across server entries does not save traffic when every client needs its own copy.

## U · Limits
No multicast, cache reuse, multiple rounds or strong local quality. Gauge stability does not imply good client adaptation.
