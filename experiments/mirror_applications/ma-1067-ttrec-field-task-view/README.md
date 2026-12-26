# MA-1067 — TT-Rec field × task Mirror view

**Hypothesis.** With a fixed tensor-train table and GMF prediction head, a compact factorized field × task code can recover held-out task-specific embedding behavior with fewer serialized bytes than independent TT-Rec tables, while matching native factorization controls.

**Mirror insertion:** this experiment adds `m` to the TT-Rec embedding readout, so field/task roles can express distinct logical embedding functions without duplicating the physical TT core bank.

Prior art: PA340 and PA343. Strong controls: independent TT tables, hard-shared TT, native additive/diagonal factorization, and a matched low-rank/FiLM control. The existing MA-1066 GPU/QPS harness cannot be reused as trained-model evidence without revalidation; protocol must explicitly decide whether its execution path is CPU-admissible for the new registered metrics. No audit has been opened.

**Feasibility finding:** the neighboring MovieLens 1M GMF screen is single-task and cannot test the registered field × task interaction. A valid run needs a licensed/public multi-task recommender dataset and MMoE plus native per-task adapter controls. No MovieLens proxy will be presented as MA-1067 evidence.

The official Criteo AI Lab now points to a 1 TB click-log dataset whose Hugging Face card declares CC-BY-NC-SA 4.0. That is not a feasible local substitute here. The MA remains NOT ESTABLISHED, rather than FAIL.
