# MA-991

H (hypothesis) A 16-entry private correction improves nearest-listener LSD by .1 dB while staying within .05 dB of dense or spatial correction.

T (fact) SONICOM 48 kHz measured P0001–30 retrieval library, P0031–36 development, P0043–48 fresh. Five calibration and 788 held directions per listener. Shared payload 19,993,244 bytes.

|method|private bytes|LSD dB|ILD error dB|us/field|
|---|---:|---:|---:|---:|
|nearest|33|5.935|7.835|1.89|
|dense|873|6.088|8.173|82.49|
|scalar|41|6.087|8.078|114.64|
|four|36|4.543|6.008|891.54|
|ordinary sparse|113|6.052|8.006|131.47|
|Mirror|113|6.052|8.006|104.40|
|kernel|4233|5.979|7.967|231.57|

D (interpretation) FAIL. Sparse correction worsens nearest LSD by .117 dB and exactly reproduces ordinary sparse predictions. Four-prototype averaging saves 77 private bytes and improves LSD by 1.509 dB relative to Mirror, with higher reconstruction time.

C (hypothesis) Five directions may overfit frequency corrections. Averaging may suppress subject-specific detail even when it improves spectral metrics.

U (unknown) Full RANF+, localization, perceptual quality and phase.
