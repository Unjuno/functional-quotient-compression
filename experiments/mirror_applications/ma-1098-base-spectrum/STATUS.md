# MA-1098 | FAIL

## H · Hypothesis
A dense leading spectral core beats diagonal and random codes by .01 balanced NLL and stays within .01 of rank one and the source span at rank-one bytes.

## T · Facts
Seeds 109801–109803. Ten one-vs-rest tasks per frozen parity MLP, averaging tasks 6–9 then seeds. Lower balanced NLL is better. Times in milliseconds per bank. See README.md for training, compute and reload.

|Method|NLL|Balanced accuracy|Rank|Bytes|Cold|Warm|
|---|---:|---:|---:|---:|---:|---:|
|Base|6.599|.5018|0|67336|.216|1.531|
|Rank four|.351|.8090|4|108296|.275|1.421|
|Rank one|.472|.7528|1|72456|.623|1.605|
|Diagonal|4.531|.5012|64|72456|1.273|1.539|
|Core|2.009|.5635|8|72456|1.282|1.518|
|Random|4.660|.5139|8|72456|.574|1.452|
|Principal span|3.305|.4982|24|264424|.408|1.478|

## D · Interpretation
FAIL. The native mean clears .80. The core improves over diagonal, random and span but misses rank one by 1.537 nats. Reconstructing the basis also raises cold load time. No warm speed claim.

## Post-hoc facts
Six native payloads replayed byte exactly. For each native update D the best dense shared approximation in Frobenius norm is P_out D P_in using the two orthogonal projectors. Average residual norm divided by native norm over held tasks then seeds follows.

|Basis|Only output constrained|Only input constrained|Both|Private rank two|
|---|---:|---:|---:|---:|
|MA-1096 source mean|.162|.588|.602|.012|
|MA-1098 parity weight|.505|.700|.797|.009|

## C · Counter-hypothesis
The shared input subspace misses native directions in all six splits. This is a common structural limitation for reproducing those updates. Different matrices can perform the same function. Fixed-step optimization and poorly scaled coordinates may also account for task loss.

## U · Limits and redesign
Two consecutive failures in the fixed two-sided adapter family warrant a pause under worker rule 5. The projection bound applies only to weight reconstruction. No necessity claim for private inputs in general. Before another structured core sweep, isolate one-sided sharing with trainable private input factors and the reverse, using equal bytes, matched update budgets and fresh splits. Include activation-weighted diagnostics and a convergence check. MA-1099 remains untested.
