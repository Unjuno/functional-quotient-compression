# MA-685 · NOT ESTABLISHED

H (hypothesis) — Runner-up reflection improves the write and suppress tradeoff over a hard margin.

T (fact) — Freeze a031e444. Seeds 68501–03. Each world has 64 keys and 512 queries in each of three classes. Three tests and 21 reload checks.

D (fact) — Mean edit error and squared leakage.

|Method|Bytes|Edit|Ambiguous|Unrelated|µs|
|---|---:|---:|---:|---:|---:|
|Always|16394|0|1|1|1.41|
|Threshold|16394|0|1|.02214|1.36|
|Margin|16394|.00781|.02214|.01172|.97|
|Soft|16394|.00040|.18548|.01516|1.23|
|Dual|24586|.00781|.02214|.01172|1.03|
|Project|16394|.00348|.10155|.01446|1.34|
|Mirror|16394|.00781|.02214|.01251|1.45|

No wrong-key writes on the edit probes. Margin and reflection differ on unrelated leakage.

D (interpretation) — NOT ESTABLISHED by gate. Reflection misses the .01 unrelated threshold and does not improve edit quality. It avoids redundant dual storage but margin already does so.

C (counter-hypothesis) — For paired competitors cosine .75 gives reflected score a minus 1.5b, usually negative at small margins. Rectification then reproduces rejection.

U — No natural prompts, trained suppression or pretrained RRDA. Easy edit retrieval limits the test.
