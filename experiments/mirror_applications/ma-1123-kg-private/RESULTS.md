# MA-1123 | FAIL

## H · Hypothesis
PairRE with four shared coefficients and two private coordinates preserves filtered MRR within .01 overall and on relations outside dictionary discovery, at fewer bytes, beating cheaper native controls.

## T · Facts
Nations official test, 402 head and tail queries per seed. Seeds 112301–112303. Means across seeds. Target means odd-index relations. Full file sizes include 2048 header bytes and 896 entity bytes.

|Method|MRR|Target MRR|Hits@1|Hits@10|Bytes|
|---|---:|---:|---:|---:|---:|
|RotatE|.53157|.55901|.30100|.98010|4704|
|PairRE|.67984|.71268|.49005|.98507|9984|
|PairRE 4+2|.61803|.65826|.41791|.98093|4886|
|Full|.51089|.52800|.28358|.96932|59264|
|Full 4+2|.60393|.58544|.43201|.98507|8470|
|TuckER|.70353|.70122|.55887|.99337|7920|

PairRE and 4+2 scored 30.47 and 25.35 million candidates/s respectively in full CPU score tensors. Maximum global RotatE phase gauge error 2.87e-6, no additional function counted.

## D · Interpretation
FAIL. PairRE saves 51.1% but loses .06181 overall and .05442 target MRR. Even 4+4 recovers only .6352 overall. A 2+4 code scores .6200 at 4740 bytes, slightly better and smaller than 4+2 on this grid.

## C · Post-hoc facts and alternative explanation
Replayed twelve full-operator payloads with identical hashes. Uncompressed training MRR is 1.0 on each seed. Projection to four dimensions without exceptions gives mean train .6318 and test .6171, improving all three test runs. Four exceptions raise train to .7176 and lower mean test to .5876. Regularization of an overfit model is plausible. TuckER reaches .7035 at exactly the same 7920 bytes as the four-dimensional projection. No Mirror-specific win.

## U · Limits
Small transductive graph. No relation-time or relation-domain generalization. Three initializations of one split. No early stopping comparison or independent replication of secondary grid findings.
