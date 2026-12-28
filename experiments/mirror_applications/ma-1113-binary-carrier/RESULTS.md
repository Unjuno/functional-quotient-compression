# MA-1113 | FAIL

## H · Hypothesis
Grouped sign masks improve balanced NLL by .01 over shared signs and stay within .02 of independent binary at fewer bytes.

## T · Facts
Seeds 111301–111303. Ten digit classifiers. Seed means, CPU timings in ms.

|Method|NLL|Balanced accuracy|Adapter B|Total B|Cold|Warm|
|---|---:|---:|---:|---:|---:|---:|
|Float32|.35948|.80710|10240|44036|.214|1.508|
|Int4|.38470|.79173|1440|35236|.706|1.469|
|Binary|1.64068|.62452|480|34276|.235|1.314|
|Shared|6.86412|.51904|197|33993|.276|1.186|
|View|6.01655|.52623|232|34028|.194|1.368|

## D · Interpretation
FAIL. View uses 32 carrier bytes, 40 mask bytes and 160 scale bytes. Saving 248 bytes over independent binary cuts the total file by only .72% and costs 9.83 accuracy points. Int4 saves 85.94% on factors and 19.98% overall versus float32 with a 1.54 point drop.

## C · Counter-hypothesis
Single-magnitude sign coding already loses information before sharing. Group orientations cannot recover differences within each eight-element segment. Training directly with binary factors may alter this result.

## U · Limits
No quantization-aware optimization, energy counters or on-device deployment. Cold timings include parsing and allocation. No speed superiority claim.
