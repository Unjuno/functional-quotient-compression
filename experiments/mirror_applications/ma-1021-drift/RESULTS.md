# MA-1021

H (hypothesis) Two fitted drift coordinates improve accuracy by one point and infidelity by 10% against individual, global and cosine calibration at equal current probes, using less storage than full.

T (fact) Seeds 102101–03. 150 Adam updates, 256 training inputs, 128 unseen inputs by 32 epochs. Primary independent drift SD .03. Each evaluation uses 1048576 simulated classification shots.

|method|bytes|calibration shots|accuracy|infidelity|CPU us|
|---|---:|---:|---:|---:|---:|
|none|160|0|.86792|.008622|.842|
|matched total|1184|49152|.91423|.001001|.948|
|individual|1184|16384|.90104|.002992|.871|
|global|288|16384|.86971|.008586|.918|
|cosine|416|16384|.88289|.007850|.944|
|Mirror|480|32768 historical + 16384 current|.91398|.001071|.862|
|full|1152|16384|.90104|.002992|.855|

D (interpretation) PROMISING at fixed current probes. Equal total probes remove the accuracy advantage. At .25 independent drift Mirror falls to .84481 vs individual .90120. The storage advantage applies to retaining all 32 epochs.

C (hypothesis) Ordinary PCA denoising on a matched two-mode generator explains the effect. Per-epoch estimation can avoid retaining historical codes.

U (unknown) Measured device drift, gate correlations, readout noise and calibration amortization.
