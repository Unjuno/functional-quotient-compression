# MA-972

H (hypothesis) Shared sparse overrides reduce storage and changed settings while keeping relative matrix error below .02 and reducing measured thermal latency.

T (fact) Numerical only. Seeds 97201–03, 32 configurations per family, direct compilation. Common-support means.

|method|bytes|relative Frobenius error|changed phases|CPU us|
|---|---:|---:|---:|---:|
|full|4192|.00121|8|48.76|
|shared|224|1.08293|0|41.98|
|Mirror|744|.00121|8|45.51|
|local|992|.00121|8|40.42|
|four bit|1120|.32815|7.45|45.09|

D (interpretation) NOT ESTABLISHED. Storage falls 82.25% but both full and sparse change 96 nominal phase bits. Under assumed loss and noise both errors rise to .08288. Moving support raises sparse error to 1.0315 versus local .1363. Independent settings give sparse error 1.4255.

C (hypothesis) Ordinary delta coding of unchanged settings explains the result. A controller can skip unchanged words even with full storage.

U (unknown) No device or calibrated trace available for thermal tuning, actual loss, settling time or energy. CPU timings cannot answer those questions.
