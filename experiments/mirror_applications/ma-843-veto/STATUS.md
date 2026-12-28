# MA-843 · FAIL

H (hypothesis) — Conditional score reflection suppresses target retrieval while disturbing neighbors less than a threshold clamp or simultaneous edits.

T (fact) — Freeze 09a2490e. Seeds 84301–03, 64 keys, eight targets, 32 noisy queries per key per noise level and ten restore cycles. Three tests and 42 reload checks.

D (fact) — Mean residual recall and neighbor score MSE by noise level. Timing at .06.

|Method|Bytes|Recall .06/.12|Neighbor .06/.12|CPU µs|
|---|---:|---:|---:|---:|
|Rank one|8211|0 / 0|.01119 / .00940|.266|
|Simultaneous|9235|0 / 0|.01105 / .00977|.226|
|Rank four|8851|.00391 / .04700|.00649 / .00599|.209|
|Weighted|9235|0 / .00131|.00761 / .00869|.283|
|Clamp|8211|0 / 0|.00205 / .00102|.280|
|Mask|8211|0 / 0|.01119 / .00940|.168|
|Mirror|8211|0 / 0|.00822 / .00408|.187|

Mirror cycle error was zero in all worlds. Distant score MSE averaged .00000374 and .00000608. Neighbor accuracy did not decrease on average.

D (interpretation) — FAIL. The clamp matches target suppression and costs the same while changing neighboring scores less.

C (counter-hypothesis) — Reflection moves each triggered score twice as far as a clamp at the null boundary. This predicts the observed fourfold squared displacement.

U — All original keys remain available. This measures reversible retrieval suppression only. No deletion, certified unlearning or native pretrained editing evidence.
