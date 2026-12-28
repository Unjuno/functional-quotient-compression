# MA-954

H (hypothesis) Paired angles within irreps recover dense task mixing within .05 of independent relative RMS and improve on gain and rank two by 5%.

T (fact) PA278. Seeds 95401–03, 16 tasks, 32 train and 128 held per task, 300 Adam updates. Mean primary drift .2 results follow.

|operator|bytes|relative RMS|us/edge|
|---|---:|---:|---:|
|independent|5248|.00558|1.39|
|shared|448|.88442|1.38|
|gain|704|.80727|1.54|
|rank two|1216|.69702|1.36|
|rank four|1984|.55654|1.48|
|private mixing|2496|.13289|1.64|
|Mirror|704|.69666|1.98|

D (interpretation) FAIL. Mean SE(3) relative discrepancy about 2e-6. Accuracy misses both recovery and rank-two margins. Clean Mirror .690 vs private .00015 supports a cross-pair mixing limitation even without drift.

C (hypothesis) Optimization could amplify the gap. MA-953 also missed with paired rotations, though its gain comparison reversed. Retire pair-only designs for the next test and allow dense task-conditioned stochastic sharing.

U (unknown) Convergence, real data and independent capacity.
