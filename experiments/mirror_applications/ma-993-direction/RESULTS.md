# MA-993

H (hypothesis) Rank 16 angular corrections beat mean, retrieval and sinusoidal fields, stay within .1 dB of dense interpolation and save bytes at 100 listeners.

T (fact) SONICOM P0001–30 train, P0031–36 development, P0049–54 fresh. Primary 32 anchors, 761 held directions.

|method|private bytes|100 listeners bytes|LSD dB|ILD dB|us/field|
|---|---:|---:|---:|---:|---:|
|mean|32|678964|4.758|6.015|1.8|
|four|36|19996844|4.620|6.164|950|
|dense|26912|3366964|3.379|5.126|3448|
|global|872|762964|4.215|5.762|60|
|sinusoidal|10952|1770964|4.080|5.883|4811|
|rank four|544|733524|3.945|5.637|3876|
|rank sixteen|2080|897204|3.410|5.034|4066|
|rank thirty-two|4128|1115444|3.275|4.922|4423|

D (interpretation) PROMISING. Rank 16 saves 73.4% at 100 listeners and beats retrieval for all six. Mean dense gap .032 dB hides a .175 dB gap on P0051. Rank 32 beats dense for all six and costs more time. At five anchors rank 16 reaches 4.435 vs dense 4.557. These are actual serialized shared and private lengths projected to 100 listeners.

C (hypothesis) Low-rank spectral smoothing may regularize sparse spatial interpolation. Ordinary PCA plus kernel ridge fully specifies this View. No unique Mirror gain.

U (unknown) Phase, dynamic playback, perceptual localization and independent corpus transfer.
