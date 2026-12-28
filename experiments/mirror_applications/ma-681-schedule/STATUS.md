# MA-681 · FAIL

H (hypothesis) — Forking a shared prefix and precomputing phase offsets improves throughput over native cached conditioning.

T (fact) — Freeze 05294259. Seeds 68101–03, 32 streams of 256 steps. Three tests and 54 reload checks.

D (fact) — Million stream steps/s by common prefix length.

|Method|Bytes|0|128|224|
|---|---:|---:|---:|---:|
|Dense table|83970|1.897|1.759|1.884|
|Dense offsets|18466|1.525|1.850|1.984|
|Cached table|83970|1.646|2.705|3.106|
|Cached offsets|18466|1.274|1.699|3.284|
|Serial|18466|.147|.136|.153|
|Mirror|18466|2.165|2.290|2.758|

Maximum relative error 7.45e-8 or less, leakage zero. Mirror adds a 65536-byte temporary table. At 224 the cached variants execute 5111808 recurrent MACs compared with 33554432 dense.

D (interpretation) — FAIL on the primary long-prefix condition. The zero-prefix throughput lead is exploratory. The common state reuse improves throughput over dense offsets but is available to all cached controls.

C (counter-hypothesis) — Building the temporary schedule amortizes poorly over only 32 divergent steps. CPU timing variability may contribute.

U — Exact known common prefix, no learned stream model, GPU or text quality evidence.
