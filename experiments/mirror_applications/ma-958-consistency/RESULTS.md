# MA-958

H (hypothesis) A scalar per task modulating the odd component gains over one point against both free consistency and raw skip while staying within .01 ECE of free.

T (fact) Seeds 95801–03, 8 tasks, 128 train and 2048 held per task, Adam 200 updates. Primary strength one means below.

|method|bytes|accuracy|ECE|MACs|us/example|
|---|---:|---:|---:|---:|---:|
|plain|1184|.75092|.14495|144|.151|
|free|1184|.75134|.13615|144|.146|
|even|1184|.70652|.16470|272|.412|
|skip|1216|.75116|.13326|273|.414|
|Mirror|1216|.75301|.14439|289|.379|
|private|1696|.75224|.14394|288|.411|

D (interpretation) NOT ESTABLISHED. The .17 point gain versus free misses the margin. Calibration worsens, inference takes 2.59 times as long and the payload grows by 32 bytes. At zero strength even pooling reaches .7400 against Mirror .7309.

C (hypothesis) Sampling variability or the ordinary head already learning the needed asymmetry may explain the small differences.

U (unknown) More seeds, calibration per task, natural image transfer.
