# MA-1133

H (hypothesis) A scalar device factor improves ISO transfer over local noise conditioning with less storage than private adapters.

T (facts) 13 SIDD-CC training captures, scenes 1–3. Seeds 113301–113303. Four ISO400 held crops across three devices, scenes 6–8. No ISO400 training. Mean PSNR, serialized weights with header, CPU batch time per crop and residual standard deviations follow.

|Method|dB|Bytes|ms|Dark|Light|
|---|---:|---:|---:|---:|---:|
|View|42.734|1136|9.24|.00561|.01140|
|Noise only|42.743|1092|3.11|.00558|.01141|
|Private|42.315|1188|9.40|.00569|.01153|
|Bias|42.579|1140|6.15|.00567|.01147|
|Noisy|40.541|256|.15|.00788|.01548|
|Mean|45.332|256|.79|.00423|.01316|

D (interpretation) FAIL by strict noise-only gate. The .009 dB difference is small compared with seed variation. No meaningful evidence for a camera advantage. Mean filtering won by 2.60 dB in aggregate despite losing in development.

C (alternative) Detail affects averaging bias. Post hoc source/diagnose.py measures RMS change from averaging the clean reference. At .00055 and .00370 the mean wins by 7.32 and 4.31 dB. At .00766 and .01130 it loses by .15 and 1.09 dB. Device, lighting and content are confounded.

U No independent test of this association, native replication, full frames or broad lighting transfer. Only four crops. Tests passed with an unclosed JSON reader warning.
