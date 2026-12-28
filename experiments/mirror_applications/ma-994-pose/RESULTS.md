# MA-994

H (hypothesis) An aligned order-eight Fourier pose field preserves held spectra, peak delay and phase within the predefined margins at fewer bytes and below 1 ms.

T (fact) SONICOM P0001 development, P0055–60 held. Each has 36 calibration and 36 held directions plus 500 updates at 720 degrees/s. Mean of per-listener statistics.

|method|bytes|LSD dB|ITD us|ILD dB|phase rad|p95 CPU us|
|---|---:|---:|---:|---:|---:|---:|
|nearest|73856|2.811|51.02|.986|.399|.95|
|linear|73856|6.290|37.23|.750|.078|5.29|
|aligned|74144|3.044|29.42|1.166|.163|117.16|
|raw eight|34944|7.181|57.48|1.254|.250|43.38|
|Mirror|35080|4.141|43.40|1.819|.258|124.69|
|order 14|59752|3.717|40.51|1.543|.233|196.05|

D (interpretation) FAIL. Spectral gap 1.097 dB exceeds the failure margin. Mirror p95 consecutive peak-delay and level jumps average 52.1 us and .498 dB vs 66.7 us and .885 dB for aligned linear. Smaller jumps can coexist with worse absolute fidelity.

C (hypothesis) Peak switching and low angular bandwidth can blur narrow spectral features. Order 14 partially recovers them.

U (unknown) Real head motion, perceptual artifacts and causal streaming convolution.
