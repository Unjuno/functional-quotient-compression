# MA-1152 · FAIL

H (hypothesis) — A four-byte room shift matches full few-shot conditioning while improving on scalar and segment controls.

T (fact) — Freeze c7926a8d. L207, D105, E112 training, L212 development. Held L227 and Q301 each with seeds 115201–03, four context and sixteen query receivers per split. Three tests, 36 reload checks.

D (fact) — Equal room and split means at eight velocity evaluations.

|Code|B total|Energy score|RMSE dB|CPU µs/query|
|---|---:|---:|---:|---:|
|None|9730|32.781|34.193|32.9|
|Scalar|9734|18.408|19.778|28.4|
|Segments|9734|20.138|21.551|30.3|
|Full|9858|2.739|3.544|33.5|
|Float DCT|9746|3.629|4.643|30.6|
|Mirror|9734|28.611|30.026|29.6|

Posthoc L227 has three coefficients outside ±31.75 on every split, DC 292–307. Q301 has zero saturation and Mirror beats segments on each split.

D (interpretation) — FAIL. Saving 12 bytes over float DCT causes a large error on L227. The matched float control isolates the cost of fixed-scale quantization.

C (counter-hypothesis) — Extrapolation by geometry ridge may require extreme corrections. A dynamic scale would need a new experiment with its storage charged.

U — Two rooms with repeated splits. No waveform realism, phase, native audiovisual baseline or GPU timing. The result addresses only this measured envelope proxy.
