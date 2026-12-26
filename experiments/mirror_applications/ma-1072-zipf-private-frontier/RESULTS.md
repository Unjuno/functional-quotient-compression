# MA-1072 · Which items benefit from a private code?

## H · Hypothesis

Rank item IDs by evidence available during training. Apply an eight-angle view to a fixed shared 16-dimensional DHE decoder. At comparable serialized bytes the chosen approach must improve future tail AUC by at least .005 over both the strongest eligible control and the strongest ordinary modification on the **same IDs**. It must retain head AUC, overall loss and CPU speed, and stay under 25% of the full-table payload. [Protocol](PROTOCOL.json) and [prior-pilot disclosure](AMENDMENTS.md).

## T · Measurements

Both panels come from MovieLens 32M. Panel A trains in 2014–2015, develops in the first half of 2016 and evaluates in the second half of 2016. Panel B uses 2018–2019 and the two halves of 2020. Distinct user remainders separate A and B. The panels share a service and can share movies. The target is an observed rating of at least four stars.

| Panel | Train | Dev | Audit | Audit users | Count 0 | Count 1–5 | Count >50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 186,241 | 90,593 | 66,699 | 748 | 4,168 | 4,425 | 41,578 |
| B | 228,736 | 72,658 | 72,601 | 795 | 4,487 | 5,401 | 44,839 |

Count columns refer to audit events grouped by the movie's training count. The primary tail combines counts 0 through 5. Training contains 11,994 movies in A and 17,304 in B. The assessment covers 8,593 and 9,888 tail events respectively.

Development seeds 107220 and 107221 selected epochs using mean overall logloss, separately for each baseline. DHE used 6, full tables 3, additive QR 1, multiplicative QR and both TT ranks 10. A smoothed item prior requires no gradient updates. For each frozen DHE, seven private operators crossed six allocation rules and budgets of 128, 512 and 2,048. Private fitting used three epochs over affected training rows. The 532 [development records](runs/development.json) selected rotation alone on 2,048 IDs with training frequency 1–5, ranked by training-only prospective item utility (`rotate.tail5.2048`). Mean development tail AUC was .570811. No other choice is eligible for promotion.

The [freeze](FRESH_FREEZE.json) at `3a782321e533f46ba7cce47e9b05e50d2818bb92` predates any audit label conversion. Seeds 107230, 107231 and 107232 each trained 133 configurations in both panels, yielding 798 records. Each configuration has a complete serialized inference payload. The selected A fit uses 1,117,446 base presentations and 546 updates plus 18,123 private presentations and 9 updates. B uses 1,372,416 and 672 plus 20,784 and 12 respectively. The temporary training cache is excluded at inference.

## Observed facts

Three-seed means. Higher AUC and throughput, lower loss and bytes are better. The private rows in this table all use the same 2,048-item allocation. Full tables, QR and TT pay for compact key dictionaries and stored cold means. DHE includes hash coefficients and normalization. Throughput includes all inference transformations on already parsed user/movie integers. [All runs](RESULTS_CORE.csv) and [all panel means](PANEL_MEANS.csv) include p95 and wall time.

| Method | Bytes A / B | Tail AUC A / B | Overall loss A / B | QPS A / B |
|---|---:|---:|---:|---:|
| Smoothed item prior | 96,591 / 139,071 | .559591 / .551508 | .643488 / .642505 | 12,598,186 / 12,810,135 |
| Full | 927,232 / 1,296,268 | .586425 / .580943 | .644249 / .650162 | 2,941,079 / 2,365,450 |
| QR addition | 74,829 / 99,545 | .535952 / .539780 | .677822 / .678463 | 1,906,550 / 2,289,065 |
| QR product | 74,829 / 99,545 | .572343 / .573046 | .661138 / .660959 | 2,096,139 / 2,049,696 |
| TT rank 4 | 63,456 / 86,060 | .572284 / .592615 | .658675 / .661413 | 963,560 / 917,456 |
| TT rank 8 | 80,258 / 104,782 | .585118 / .611003 | .645700 / .650336 | 485,641 / 458,895 |
| DHE | 39,409 | .584116 / .580373 | .688169 / .694594 | 222,570 / 209,175 |
| DHE + one bias | 55,975 | .587937 / .584695 | .687782 / .693951 | 200,938 / 206,383 |
| DHE + paired gain | 113,319 | .588430 / .585567 | .687826 / .693935 | 181,919 / 183,122 |
| **DHE + rotation** | **113,321** | **.586176 / .583447** | **.687920 / .694094** | **171,332 / 186,547** |
| DHE + residual | 178,860 | .589260 / .586978 | .687731 / .693772 | 196,955 / 188,113 |
| DHE + gain + residual | 244,396 | .592553 / .591029 | .687672 / .693524 | 210,322 / 186,081 |
| DHE + rotation + residual | 244,398 | .590868 / .589519 | .687619 / .693497 | 205,784 / 188,084 |

Dense per-query work is 16,912 MACs for the shared DHE and all private variants, plus 128 integer hashes, BatchNorm, Mish and the selected operator. The dense masked rotation executes eight cosines and sines, 32 multiplies and 16 signed additions even for unallocated rows. Counts for the full, QR and TT rank-4/8 comparators are 16, 16 and 272/784 MACs respectively, plus lookup and composition. Query batch size is 512. Tiny CPU timings can vary by implementation and system load. Training epochs differ, so no equal-update claim is made.

### Decision checks

Δ columns are selected tail AUC minus the relevant comparator. Overall loss Δ is relative to full tables. Speed is relative to the unmodified DHE in the same run.

| Panel and seed | Best within budget | Δ best | Δ same IDs | Overall loss Δ | QPS ratio |
|---|---|---:|---:|---:|---:|
| A 107230 | Gain, random 2,048 | −.005895 | −.003068 | +.053944 | .852 |
| A 107231 | Bias, random 2,048 | −.003786 | −.001404 | +.039566 | .857 |
| A 107232 | TT8 | −.009495 | −.002626 | +.037503 | .625 |
| B 107230 | TT8 | −.025799 | −.004397 | +.061017 | .820 |
| B 107231 | TT8 | −.028264 | +.000303 | +.027970 | .985 |
| B 107232 | TT8 | −.028605 | −.003215 | +.042809 | .887 |

## D · FAIL

Both AUC margin tests and the full-table loss tolerance fail in all six runs. Speed misses once. The selected model uses 12.22% and 8.74% of full payloads in A and B. All six runs pass storage, overall loss vs DHE and head AUC vs DHE. The selected codes cannot affect head items. Their head AUC difference is exactly zero by construction.

**Interpretation.** DHE already achieves most of the storage reduction. The rotation adds 73,912 B to DHE. A single bias per selected item adds 16,566 B, with higher mean tail AUC and lower overall logloss in both panels. At 2,048 rows the simpler bias uses 50.6% less total storage than the selected rotation. No incremental Mirror frontier win follows from the reduction against full tables.

### How much of the tail is reachable?

**Fact.** For the chosen 2,048 slots, only 1,160 (A) and 1,353 (B) selected IDs occur in both subperiods used to estimate utility. Every other selected ID has zero estimate and falls back to the tie rule. Of the selected IDs, 920 and 1,061 occur again in the audit. Their codes serve 1,813/8,593 (21.1%) and 1,862/9,888 (18.8%) of the tail interactions. The 2,048 highest-frequency movies touch no tail events. Fully unrestricted utility ranking serves 231 and 199 tail events respectively. Singleton-only selection has no nonzero utility estimates. [All support counts](runs/supplement.json).

**Interpretation.** The fixed-size tail policy beats top frequency in tail loss on all six runs. Top frequency is better in overall loss by .00685–.01221. Tail loss is also worse than random allocation in one A seed. The predeclared allocation signal fails. An improvement over the frequency policy on rare items alone is a weak test because it has no tail coverage.

For [the paired user bootstrap](runs/bootstrap.json), each panel retained 2,000 draws. The differences below are rotation minus comparator for tail AUC. The intervals reflect sampling among the 607 and 617 users with tail events conditional on the fitted models and calendar windows.

| Comparator | A Δ and 95% interval | B Δ and 95% interval |
|---|---:|---:|
| Shared DHE | +.002060 [.001126, .002988] | +.003075 [.002396, .004031] |
| Same-ID gain | −.002254 [−.003215, −.001286] | −.002119 [−.002908, −.001488] |
| Same-ID residual | −.003084 [−.004375, −.001736] | −.003531 [−.004663, −.002652] |
| Frequency allocation | same as DHE | same as DHE |

### Measured frontiers

On the descriptive [mean frontier](runs/frontiers.json), the matched single bias dominates the selected rotation in both panels for bytes, tail AUC, head AUC, overall loss and QPS. TT8 also dominates in B. DHE is smallest at 39,409 B. The count prior has the lowest mean overall loss, highest QPS and highest AUC on **seen** rare movies (1–5) in both panels, although its pooled 0–5 AUC is weaker. The highest mean pooled tail AUC in A is .595330 for random allocation with gain and translation. In B it is .611003 for TT8. Those extremes are descriptive over 133 configurations. They were not selected for confirmation. The [interactive plot](EXPLORER.html) lets readers inspect any two displayed axes in Japanese.

## C · Alternative mechanisms

**Private state.** The same-ID gain and bias are strong simple explanations. A 16-value residual can express any single stationary effective item vector. For the 12 fitted rotation and rotation-plus-translation models on the selected IDs, [re-encoding](SUPPLEMENT.md) the effective vectors as replacements gave a maximum absolute logit discrepancy of zero in both panels. The re-encoded payload is 178,859 B. Pure rotation is 65,538 B smaller. Rotation plus translation is 65,539 B larger. These statements concern how an already fitted predictor can be stored. They differ from the quality achieved when training a replacement from scratch.

**User support, exploratory.** Among the 66,699 and 72,601 later interactions, only 8,100 and 10,961 respectively have a user ID observed during training. The full tables use a fallback mean vector. DHE hashes unseen IDs. The [post hoc diagnostic](COLD_USER_DIAGNOSTIC.md), formulated after inspection of the first A run, charges a sorted int32 training-user list and the unweighted mean of the training-user embeddings. It changes only unrecognized users. [All 18 transformed payloads](runs/unknown_users.json) restore exactly and leave known-user predictions identical.

| Method | Overall loss A / B | Tail AUC A / B | Bytes A / B |
|---|---:|---:|---:|
| DHE with mean fallback | .648522 / .650762 | .587905 / .598128 | 46,209 / 46,677 |
| Rotation with mean fallback | .648286 / .650315 | .590668 / .602095 | 120,122 / 120,590 |
| Bias with mean fallback | .648152 / .650168 | .593039 / .603933 | 62,775 / 63,243 |

DHE alone improves overall loss by .039647 and .043832 with the fallback. Its remaining gaps to full are .004273 and .000600. The zero-change check on known users identifies the improvement with the changed fallback on these samples. Achieving a better future result is still a hypothesis. The first audit remains a FAIL. An independent AM-03 is specified separately.

## Verification and U · Limits

[Verification](VERIFICATION.json) reproduces all 798 paid byte strings and logit hashes. Independent scoring checks 7,182 sets of metrics with maximum absolute difference 2.23e−16 or less. For every private model, unallocated rows reproduce DHE exactly. Fifteen unit tests pass. [Secondary checks](SUPPLEMENT_VERIFICATION.json) cover the summary table, re-encodings and exploratory interventions. Standalone mean training times for the selected setup are 12.16 and 14.16 seconds including base training, full training-embedding extraction, ranking, selection and private fitting.

The old MovieLens 1M pilot is retired as detailed in [AMENDMENTS.md](AMENDMENTS.md). Both new windows have many cold users and cold movies. A code for a known item cannot specialize a wholly unseen ID. The provisioning and speed of optimized TT-Rec on GPUs, real click prediction and near-convergence capacity remain untested. Equal private training epochs across allocation policies do not equalize affected events or updates. The ID support and cost columns are necessary context for that comparison.

## AM-03 · Separate confirmation, 2026-12-26

A paid membership bitset and the mean of distinct training-user embeddings improved DHE logloss by .039404 and .038622 on two further user and calendar cohorts. This qualifies as PROMISING for a simple fallback. The stronger comparison against an item prior and full tables failed. The matched item rotations miss the tail AUC gate in all six fits. [Protocol](confirmation/PROTOCOL.json) · [Results and limitations](confirmation/RESULTS.md) · [Verification](confirmation/VERIFICATION.json).
