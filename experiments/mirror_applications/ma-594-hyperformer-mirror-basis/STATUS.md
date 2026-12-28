# MA-594 · FAIL after reopening

H (hypothesis) — Conjugating a nonlinear hidden activation by context rotations improves seen and held adapter fidelity over gain and paired controls while approaching full generation.

T (fact) — Freeze 419db835. Worlds 59401–03. 48 seen contexts, 16 withheld, 32 training inputs per seen context and 64 independent evaluation inputs per context. Adam 500 updates. Three tests, 24 reload checks.

D (fact) — Mean relative RMS errors and CPU timing.

|Method|Bytes|Seen|Held|µs/input|
|---|---:|---:|---:|---:|
|Tied|514|.468|.465|.025|
|Gain|738|.447|.446|.054|
|FiLM|962|.440|.443|.076|
|Two atoms|1650|.369|.378|.039|
|MLP|7634|.234|.297|.070|
|Private|32770|.299|1.296|.045|
|Mixing|738|.438|.445|.216|
|Mirror|738|.463|.457|.232|

D (interpretation) — FAIL. Equal-byte gain beats rotations in both errors and time. The changed insertion resolves the prior direct generator alias but misses functional fidelity.

C (counter-hypothesis) — Orthogonal conjugation preserves the linear component of GELU while the teacher changes both linear maps. Nonorthogonal mixing permits rescaling.

U — No near-convergence, native HyperFormer++ or language task claim. Reopening concerns this insertion only.
