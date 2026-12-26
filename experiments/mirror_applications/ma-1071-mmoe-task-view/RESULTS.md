# MA-1071 · Held-out restaurant facets by region

## H · Preregistered hypothesis

A task factor and a region factor on the gate logits should replace six pair-specific gates and towers, retain each held facet's quality and outperform simpler shared controls. The [protocol](PROTOCOL.json) requires a .005 loss improvement over the best comparator, .002 over disabling both factors, per-cell safeguards, at most 90% of the six-pair payload, at most 105% of the three-gate payload, and at least 60% of native throughput in **every** fresh seed.

## T · Design

The data comprise 1,161 restaurant interactions, split by a fixed hash of user and restaurant within three latitude bands. The 695 training and 174 development interactions expose only the six off-diagonal region-by-facet cells. The audit scores all three facets on 292 new interactions. User and restaurant identities can recur. The held diagonal contains 30 southern overall ratings (13 positive), 231 central food ratings (104 positive) and 31 northern service ratings (9 positive). Every loss and AUC average weights the relevant cells equally.

Development seeds 107100–107102 selected five epochs by the native observed-cell loss. At 2, 5, 10, 20 and 40 epochs the mean was .655873, .601795, .712292, 1.636277 and 3.818699 respectively. The [freeze](FRESH_FREEZE.json) at `7c94b27e3153710c4dca006932be5f91c38be52b` predates use of any held labels. Five fresh seeds 107110–107114 each fit nine methods with 55 Adam updates and 3,475 interaction presentations. The main methods receive 6,950 labels. Two fully supervised references receive 10,425, using the same training events. Audit interactions never train a model.

## Observed facts

Averages over five training seeds on **one** panel. Lower logloss and higher AUC are better. Seen loss evaluates the other six cells on new events. Bytes include the sorted item keys, field embeddings, expert bank, gates, towers, factors and reconstruction header. Dense MACs count all maps and mixtures actually computed per interaction. The six- and nine-gate references compute all corresponding towers before selection. See [per-seed results](RESULTS_CORE.csv) for view operations, p95 timings and all three cell scores. Timings cover in-memory CPU evaluation on one thread, 256 interactions per batch.

| Method | Held loss | Held AUC | Seen loss | Bytes | MACs | QPS | Fit s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform | .646514 | .628953 | .630136 | 9,896 | 1,128 | 881,041 | .072 |
| Native | .650865 | .603031 | .639529 | 11,160 | 1,416 | 865,207 | .076 |
| Six pair gates | .669537 | .564512 | .648042 | 13,355 | 2,064 | 458,810 | .092 |
| Bias | .650997 | .606849 | .641186 | 11,251 | 1,416 | 825,713 | .081 |
| Gain | .653339 | .592440 | .645238 | 11,253 | 1,416 | 590,608 | .104 |
| Rank one | .653023 | .600988 | .640771 | 11,339 | 1,416 | 709,721 | .089 |
| Mirror | .649798 | .608052 | .640497 | 11,255 | 1,416 | 528,340 | .108 |
| Nine gates, extra labels | .665336 | .602730 | .644973 | 15,556 | 2,712 | 451,807 | .088 |
| Independent, extra labels | .684049 | .580048 | .657380 | 75,978 | 8,856 | 244,149 | .118 |

### Held cells and interventions

| Method | South overall AUC | Central food AUC | North service AUC |
|---|---:|---:|---:|
| Uniform | .594570 | .664007 | .628283 |
| Native | .580090 | .564355 | .664646 |
| Six pair gates | .529412 | .528770 | .635354 |
| Mirror | .579186 | .572244 | .672727 |

Removing both angle factors at fixed weights changes the mean gate distribution by .0455 in total variation and probabilities by .00515 in mean absolute value, evaluated over all outputs. Held loss changes from .649798 to .650199. Removing just the task factor yields .649564, and removing just the region factor yields .650384. The address affects predictions. The observed mean incremental loss reduction of .000401 is below the .002 within-model threshold.

| Seed | Best comparator | Its loss minus Mirror | Disabled loss minus Mirror | Worst AUC Δ vs native | QPS/native |
|---|---|---:|---:|---:|---:|
|107110|Uniform|−.018728|+.000604|−.022624|68.9%|
|107111|Gain|+.001390|+.002442|+.004525|57.6%|
|107112|Native|−.000905|+.001097|−.002953|66.0%|
|107113|Uniform|−.011038|−.000271|−.010101|57.7%|
|107114|Rank one|−.003931|−.001868|−.009050|56.7%|

All 2,000 paired bootstrap samples from 118 audit users contain all three regions. The mean held loss difference, Mirror minus native, is −.001066 with percentile interval [−.003918, +.001111]. Against uniform it is +.003285 [−.009892, +.015813]. Against six pair gates it is −.019739 [−.057242, +.019424]. The descriptive 95% intervals condition on the fitted weights. They omit refitting uncertainty and dependence through restaurants. Details are in [audit results](runs/audit.json).

## D · FAIL

The best-control gate misses on all five seeds. Four miss the zero-intervention gate and three miss throughput. Seed 107110 also misses the worst-cell native AUC tolerance and the six-gate loss tolerance. The observed-cell loss and both payload limits pass for all seeds.

**Interpretation.** Relative to six pair-specific gates and towers, Mirror saves 2,100 B (15.72%). Native saves 2,195 B with the same expert bank and three task towers. The rotation adds 95 B to native. Uniform gives better mean held loss, mean held AUC, mean seen loss, fewer bytes and higher QPS than Mirror, although Mirror has better northern service AUC. The mean quality differences have considerable sampling uncertainty. The failure is against a prespecified improvement threshold. It does not demonstrate universal inferiority.

## C · Strongest alternative

The small sample may favor pooled estimates over regional specialization. Each sparsely represented band supplies fewer than 75 training events. The high development loss after 10 epochs and the performance of the fully separate models are consistent with high variance. A region-specific bias can also be absorbed exactly into the weights on region one-hot inputs, as tested. The comparisons do not identify finite sample size as the unique cause.

## Post hoc gate absorption

[This diagnostic](FOLDING.md) was specified after the frozen result. Let P center the six logits, A be the task rotation and B the regional rotation. The task matrix and centering can be incorporated into the existing task affine gate by replacing (W,b) with (APW,APb). The remaining B still depends on region. A complete expansion creates nine affine gates with three shared towers. These alternatives use the trained parameters with no learning or new selection.

| Deployment | Tensor Δ bytes vs Mirror | Actual bytes | Dense MACs | Interleaved QPS |
|---|---:|---:|---:|---:|
| Native reference | — | 11,160 | 1,416 | 805,371 |
| Original Mirror | 0 | 11,255 | 1,416 | 499,099 |
| Absorb task factor | −36 | 11,276 | 1,416 | 586,814 |
| Expand nine gates | +2,376 | 13,671 | 1,992 | 718,938 |

[Across five seeds](runs/folded.json), both transformations reproduce logits within 9.54e−7 and gate weights within 2.99e−7 on all audit interactions. The task fold removes nine floats. Its revised decoding header and layout add a net 57 B of metadata, so this self-describing codec actually grows by 21 B. The extra header length is an implementation choice. Neither folded variant changes the primary decision.

### Relationship to MA-1070

Both experiments failed their prespecified improvements. The interventions locate different limitations. In [MA-1070](../ma-1070-mmoe-task-view/RESULTS.md) a task rotation before a shared expert nonlinearity can be folded by materializing two banks. The remaining like gap is sensitive to encoder separation on development dates. Here a task rotation on a **private affine gate** is exactly redundant at inference without increasing the number of gates. Uniform routing leads the mean held metrics on a small panel. The two tests do not show one common structural cause across the family. Repeating either rotation on the same targets would not answer the remaining question about private input state.

## Verification and U · Limits

The [verifier](VERIFICATION.json) retrained all 45 fits, matched the serialized payload and logit file hashes exactly and recomputed 540 sets of cell metrics, including 15 interventions. The largest absolute discrepancy is below 3.34e−16. The bootstrap reproduces and nine tests pass.

No inference about unseen regions, prospective ranking, causal impact, production serving or capacity follows. One held cell represents each facet. Facet effects and region effects on this diagonal cannot be isolated from each other. A separate larger sample with several held cells per facet would be needed for that inference.
