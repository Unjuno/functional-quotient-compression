# MA-1112 | NOT ESTABLISHED

## H · Hypothesis
Aliasing shared projections preserves specialist outputs with lower memory and switch latency than copying.

## T · Facts
Seeds 111201–111203. Four agents, 32 alternating probes per length and seed. CPU unique array bytes, serialized cache bytes and mean seed p95 in microseconds.

|Method|128 resident|128 file|128 p95|512 resident|512 file|512 p95|
|---|---:|---:|---:|---:|---:|---:|
|Native|524436|526122|845|2097684|2099370|397|
|Refill|148|898|4602|532|1282|26487|
|Alias|327828|329756|534|1311252|1313180|451|
|Copy|524436|527066|436|2097684|2100314|1055|
|Replay|65684|66668|2249|262676|263660|13090|
|Late|131220|132204|589|524820|525804|561|

Alias, copy, refill and replay stay within 1.78e-15 of native logits. Late differs by up to 1.142 with intentionally different activation semantics. See RESULTS_CORE.csv for cold costs, random NLL and token hashes.

## D · Interpretation
NOT ESTABLISHED for GPU serving. Alias saves 196608 and 786432 resident bytes through three avoided prefix duplicates. Relative to copy, p95 worsens at 128 and improves at 512. No consistent speed claim.

## C · Counter-hypothesis
Fixed order and CPU scheduling may explain timing differences. Token equality alone cannot make late activation equivalent to full specialist prefill.

## U · Limits
No CUDA device, fused controls, long-context language evaluation or peak VRAM. Resident bytes cover persistent CPU arrays only.
