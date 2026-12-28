# MA-992

H (hypothesis) Eight signed bytes plus header preserve float quality and improve on the population mean by .1 dB.

T (fact) CIPIC complete cases, 24 training and 5 development listeners. Fresh IDs 153,154,155,156,162,163. 1250 measured directions per listener.

|method|shared bytes|private bytes|LSD dB|angle degrees|CPU us|
|---|---:|---:|---:|---:|---:|
|mean|500128|16|4.543|19.78|.29|
|nearest|12003560|17|6.329|36.42|.40|
|float|4501448|48|4.792|22.85|426|
|half|4501448|32|4.792|22.85|462|
|int8|4501480|24|4.791|22.88|419|
|Mirror|4501480|24|4.791|22.88|389|
|oracle|4500128|48|4.214|15.95|347|

D (interpretation) FAIL. Quantization changes LSD by only .0012 dB but the full predictor trails the mean by .25 dB. The ordinary int8 arm is identical. The oracle projects measured spectra and cannot be deployed from dimensions alone.

C (hypothesis) Both MA-991 and MA-992 struggle to infer a useful personal correction from limited cues. The oracle gap suggests testing directional acoustic anchors and interpolation before further precision reductions.

U (unknown) Nonlinear anthropometric predictors, more complete cases and perceptual outcomes.
