# MA-1155 · FAIL

H (hypothesis) — A 24-byte room adapter improves spectral quality over scalar and rank-one adaptation without losing decay and direct ratio accuracy.

T (fact) — Freeze d0000e16. Train L207 E112 D105, develop L212. C236 and Hotel Room112 each with three repeated splits 115501–03, nested 1/4/8 support and 16 separate receivers. One parameterized unit test and 144 reload checks.

D (fact) — Equal means at four shots.

|Method|Bytes|LSD dB|RT60 s|DRR dB|Responses/s|
|---|---:|---:|---:|---:|---:|
|Geometry|38403|9.865|.498|3.667|6240|
|Scalar|38411|9.865|.498|3.667|6130|
|Slope|38411|9.807|.085|3.544|4985|
|Rank one|38959|9.623|.070|3.081|6440|
|Full|38915|9.572|.063|2.841|6345|
|Nearest|131251|9.463|.088|3.154|511214|
|Segments|38427|9.741|.067|3.335|6406|
|Mirror|38427|9.696|.064|3.314|5596|

Mirror LSD at one and eight shots was 9.892 and 9.671 dB respectively. At eight shots rank one gave 9.718 and retrieval 9.006 dB at 262499 bytes.

D (interpretation) — FAIL on primary spectral gate. At matched bytes Mirror improves all three four-shot errors over segment means but is slower. Full offsets cost 488 more bytes and improve all three errors.

C (counter-hypothesis) — Low-frequency smoothing favors decay. A common phase carrier limits spatial reconstruction.

U — Two rooms with repeated splits. No native NAF, NAMS, TA-RIR or RAF comparison. MA-1154 addressed observed sparse coding, whereas this failure concerns interpolation. No shared failure mechanism established.
