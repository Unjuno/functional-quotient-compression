# MA-987

H (hypothesis) A ramp saves storage and improves EVM over native steering while preserving beam power.

T (fact) Seeds 98701–03, 32 states and 16384 eight-stream vectors per world. Primary .1 rad jitter means. Five feedback bits per state except fixed (zero). Worst ideal guard ratio -316.7 dBc.

|method|bytes|EVM|gain|CPU us|
|---|---:|---:|---:|---:|
|flat|16512|<.000001|1|.0768|
|fixed|128|1.32736|.11613|.0747|
|grid|160|.86965|.75203|.0753|
|phase|384|.00689|.99996|.0673|
|steer|192|.09289|.99182|.0680|
|Mirror|192|.09289|.99182|.0676|

D (interpretation) FAIL. All nine seed and jitter combinations gave identical decoded Mirror and native steering matrices. EVM grows from .00182 to .45280 between zero and .5 jitter. Eight antenna settings recover low EVM at twice the payload.

C (hypothesis) The closed-form scalar projection is the ordinary least squares steering fit. Structural compression accounts for the entire apparent advantage over flat.

U (unknown) Field channels, phase estimation, RF distortion, nonlinear spectral emissions and hardware latency.
