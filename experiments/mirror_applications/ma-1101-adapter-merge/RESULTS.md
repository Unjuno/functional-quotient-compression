# MA-1101 | NOT ESTABLISHED

## H · Hypothesis
Diagonal retrieval and mean composition each retain balanced NLL within .02 of their independent and dense controls while reducing bank bytes.

## T · Facts
Seeds 110101–110103. All ten tasks included in basis construction. Retrieval averages ten held-image binary tasks. Composition tests a five-digit union. Mean balanced accuracy and NLL.

|Method|Retrieval accuracy|Retrieval NLL|Bank bytes|Union accuracy|Union NLL|Standalone bytes|
|---|---:|---:|---:|---:|---:|---:|
|Independent / folded mean|.8102|.3689|87944|.4678|1.8355|67464|
|View|.5254|1.2102|76296|.4677|1.8060|75720|
|CtM4|.6850|.8519|72840|.4672|1.8061|71688|
|CtM8|.7806|.4510|80776|.4653|1.9753|76168|
|CtM16|.8100|.3688|104328|.4678|1.8385|85896|

See RESULTS_CORE.csv for base and rank-two truncated mean, ranks and CPU timings. View warm retrieval averaged 2.37 ms versus 2.52 ms independent over 540 images and ten roles.

## D · Interpretation
NOT ESTABLISHED because the dense mean misses the .55 composition floor. Matching a weak merge gives no evidence of preserved utility. Retrieval alone favors CtM4 over View on both quality and storage. CtM16 recovers independent quality at higher cost.

## C · Counter-hypothesis
Each positive example for one digit is a negative for four other components. Averaging their updates may suppress positives regardless of codec. An explicit union of predictions could behave differently.

## U · Limits
Fixed weights, scalar classifier, random splits and no validation-selected calibration. No general inference about instruction merging or unseen-task transfer.
