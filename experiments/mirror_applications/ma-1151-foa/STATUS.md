# MA-1151 · PROMISING on the registered gate

H (hypothesis) — Four directional bytes improve complex FOA prediction versus scalar and rank-one updates without sacrificing phase.

T (fact) — Freeze e1f32d31. Synthetic seeds 115101–03, 24 fresh rooms total. Eight calibration and 24 unseen microphones per room. Three tests and 192 reload checks.

D (fact) — Equal seed means, total bytes per eight rooms.

|Variant|B|NMSE|Phase rad|CPU µs/query|
|---|---:|---:|---:|---:|
|Frozen|263|.11712|.1663|30.7|
|Scalar|295|.09996|.1663|56.7|
|Rank one|903|.06959|.1131|33.5|
|Full|2311|.02332|.0601|31.5|
|Float direction|391|.05749|.0993|68.3|
|Float walls|455|.00446|.0259|87.5|
|Mirror|295|.05743|.0993|62.4|
|Packed walls|295|.00473|.0270|88.7|

D (interpretation) — PROMISING by mean gate. All three seeds beat rank one on error but rendering costs more. Quantization has little effect. The matched wall code reduces error by about 92% relative to Mirror at higher runtime. No Mirror-specific superiority.

C (counter-hypothesis) — Known geometry lets wall indexing match the six independent factors exactly. Directional gains entangle walls as microphone positions change.

U — No late reflections, measured rooms, native DANF LoRA training or GPU timing. Readout SVD is a proxy.
