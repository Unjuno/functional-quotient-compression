# MA-1015

H (hypothesis) Two site angles improve shared PSNR by .2 dB and beat matched gains by .1 dB while staying near private and FiLM accuracy.

T (fact) Seeds 101501–03, three synthetic sites per seed, 32 source images, four calibration and twelve held images per site. 80 source and 32 site updates. 4x undersampling.

|method|bytes|PSNR dB|SSIM|reencoded residual|calibration s|us/image|
|---|---:|---:|---:|---:|---:|---:|
|zero|49280|26.262|.8139|.01091|.003|9.94|
|shared|51352|31.304|.9052|.00610|.002|194.71|
|gain|51376|31.205|.9048|.00612|.362|234.29|
|FiLM|51448|30.944|.8959|.00625|.378|218.42|
|private|55496|27.669|.8336|.01052|.553|237.83|
|Mirror|51376|31.288|.9041|.00614|.504|263.09|

D (interpretation) FAIL. Unadapted shared has the best mean fidelity and beats Mirror on cost. All projected coil residuals are zero by construction. Re-encoding the combined image produces nonzero residuals.

C (hypothesis) One held line per support image may overfit larger updates. Poor private tuning is not evidence of additional capacity.

U (unknown) Acquired scans, learned sensitivities, clinical validity and separately tuned calibration budgets.
