# MA-973

H (hypothesis) Additive phase codes reduce bytes below half full while keeping stressed error within .02 of full and .01 of task-specific linear slopes.

T (fact) Seeds 97301–03, 16 tasks by 8 wavelengths, direct compilation. Primary slope variation .05.

|method|bytes|configuration error|stressed error|CPU us/map|
|---|---:|---:|---:|---:|
|full|16512|.00126|.20916|26.08|
|byte|8320|.01996|.21038|25.18|
|task|2176|.27717|.32941|27.78|
|linear|4224|.00149|.20916|26.19|
|Mirror|2304|.09133|.22706|27.10|
|rank1|2464|.08527|.22463|23.29|

D (interpretation) NOT ESTABLISHED. Gap .0179 misses the linear margin. At zero interaction Mirror matches linear. At .25 its stressed error reaches .4684. Primary simulated loss spans .420 to .699 dB, leakage relative to unmixed field is -25.43 dB. Dispersion alone with configuration gives .2297 error, loss .1089 and mixing .1076.

C (hypothesis) Common optical degradation masks configuration error. Ordinary per-task slope regression matches the generator.

U (unknown) Calibrated dispersion, physical filtering, switching and power.
