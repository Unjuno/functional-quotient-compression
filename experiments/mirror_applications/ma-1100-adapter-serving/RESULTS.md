# MA-1100 | NOT ESTABLISHED

## H · Hypothesis
Signed diagonal codes reduce storage and p95 time versus clustered dense cores while retaining relative error at most .05.

## T · Facts
Seeds 110001–110003, 1024 rank-two synthetic updates in 16 families. Per trace and seed, 240 timed batches of 16 after 16 warmups. Means of seed-level measurements. P95 in microseconds per CPU batch, uniform then Zipf 1.2.

|Method|Bank bytes|Uniform error|Zipf error|Uniform p95|Zipf p95|
|---|---:|---:|---:|---:|---:|
|Independent|1065964|0|0|51.63|32.99|
|Global|283868|.9590|.9665|83.03|184.10|
|Cluster|346574|2.51e-7|2.54e-7|159.41|88.76|
|View|117198|.9236|.9344|83.41|74.45|

## D · Interpretation
NOT ESTABLISHED for GPU serving. No CUDA device or S-LoRA and Punica kernel measurements. CPU View misses the quality gate despite 66.2% savings over cluster. Cluster retains fidelity with 67.5% savings over independent. Measured p95 is noisy and order dependent.

## C · Counter-hypothesis
Synthetic Gaussian factors mix directions freely inside each family. Dropping off-diagonal entries loses most of the update even with perfect family assignment. Natural aligned adapters could differ.

## U · Limits
Oracle clustering favors both clustered methods. No LLM TTFT, GPU residency, launch counts, paging, IO contention, KV or natural task quality measured. The 1024 addresses do not demonstrate independent useful skills.
