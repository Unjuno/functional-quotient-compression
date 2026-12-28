# MA-749 · FAIL

H (hypothesis) — Gating private corrections by a positive shared score improves rare-relation ranking while protecting common links.

T (fact) — Freeze 6f9b8cb9. Nations seeds 74901–03, 200 full-batch updates, 22 rare relations. Three tests and 24 reload checks.

D (fact) — Mean filtered MRR, 26 rare and 376 common head/tail queries.

|Method|Bytes|Private B|Rare|Common|Overall|µs|
|---|---:|---:|---:|---:|---:|---:|
|Shared|7920|0|.568|.706|.697|51|
|Unconditional|13574|5654|.385|.707|.686|178|
|Random|13574|5654|.530|.659|.650|181|
|Full private|30470|22550|.365|.730|.706|107|
|Independent|59264|56320|.255|.521|.504|29|
|Soft|13574|5654|.349|.705|.682|155|
|Diagonal|9350|1430|.614|.711|.705|101|
|Mirror|13574|5654|.456|.709|.692|191|

Diagonal beat shared on rare MRR in all three seeds. Travel/conflict label groups had 16/12 queries. Mirror scored .584/.522 vs diagonal .641/.579.

D (interpretation) — FAIL. The diagonal residual uses 15.3% of its total payload and beats the 41.7% gated allocation. Full private gives the highest overall score while hurting rare links.

C (counter-hypothesis) — Gating blocks corrections to negative scores. The data may support only a few private coordinates. MA-746 and MA-749 both favor ordinary vector controls. Pause further angular or sign gating on this split and use vector baselines for future comparisons.

U — Only 13 rare test links. Fresh seeds reuse one graph. Joint optimization can change shared scores. No unseen-relation or causal attribution claim.
