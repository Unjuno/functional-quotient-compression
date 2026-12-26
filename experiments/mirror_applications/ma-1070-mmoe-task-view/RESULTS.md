# MA-1070 · Two observed actions with one expert bank

## H · Preregistered hypothesis

A task-specific Givens rotation just before each expert's ReLU adds useful specialization beyond separately learned task gates. Every training seed must gain at least 0.002 ROC AUC for **each** objective over the strongest shared alternative for that objective and seed. The code must also outperform its own zero intervention, stay within 0.005 AUC of fully separate models, stay within 0.002 logloss of native, fit the payload limits and deliver 80% of native QPS.

## T · Design

The committed [protocol](PROTOCOL.json) and [freeze](FRESH_FREEZE.json) precede access to the later KuaiRand-1K log. The 1/8 sample contains 462,947 training displays, 169,272 development displays and 831,718 later displays. The audit includes 314,048 positive click/valid-play events and 13,263 likes. The two targets come from the same display. The UI affects the interpretation of the click field. There are no post-display features.

Seven methods each trained for three epochs (1,388,841 example presentations, 681 Adam updates). Two development seeds selected the same epoch for all. Fresh initialization seeds 107010, 107011 and 107012 replayed a single later period. The training pass, loader and shared initialization are paired. The private control duplicates the embeddings and affine experts. All task towers remain separate. See [source](source/model.py) for the interface and [README](README.md) for source and reproduction details.

## Observed facts

Arithmetic means across training seeds. AUC and AP are higher-is-better. Duration is fitting wall time. QPS is paired predictions per second on already encoded displays, one CPU thread. Batch p95 is the mean of seed-specific p95 timings in milliseconds, batch size 1,024. MACs count the dense linear maps and mixtures per display. View arithmetic and timing distributions are in [the per-run table](RESULTS_CORE.csv).

| Method | Click AUC | Like AUC | Like AP | Bytes | MACs | QPS | p95 ms | Fit s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | .759648 | .859311 | .226250 | 188,025 | 6,048 | 910,428 | 2.341 | 6.31 |
| MMoE | .759276 | .867183 | .240952 | 189,318 | 6,336 | 695,109 | 2.956 | 7.52 |
| Paired gain | .759355 | .867641 | .238376 | 190,102 | 6,336 | 522,258 | 3.581 | 8.89 |
| FiLM | .759336 | .867257 | .240420 | 192,406 | 6,336 | 477,567 | 4.179 | 9.45 |
| Rank one | .759535 | .869450 | .244791 | 192,023 | 10,944 | 492,471 | 3.964 | 9.31 |
| Mirror | .759297 | .866662 | .240345 | 190,104 | 6,336 | 228,505 | 6.252 | 17.29 |
| Independent | .760432 | .889035 | .250473 | 372,452 | 10,944 | 537,371 | 3.387 | 10.62 |

### Decision by seed

The AUC differences below subtract each target's best shared control. The zero column subtracts the same fitted model with its angles set to zero. Both rows share exactly the same routing weights and input.

| Seed | Click Δ (control) | Like Δ (control) | Click Δ vs zero | Like Δ vs zero | QPS/native |
|---|---:|---:|---:|---:|---:|
| 107010 | −.000503 (rank one) | −.003056 (rank one) | +.000352 | −.000120 | 36.3% |
| 107011 | −.000916 (uniform) | −.001948 (rank one) | +.000669 | −.000013 | 27.8% |
| 107012 | +.000042 (gain) | −.003360 (rank one) | +.000870 | −.000287 | 36.1% |

The shared expert gradient cosine on 16 training batches averaged −.0101 with Mirror and −.0095 with native. This local gradient diagnostic does not establish the cause of transfer. Only 121 later displays repeat a sampled training user-video pair. There is a single positive like among them. Their AUC is too sensitive to that one observation to support a repeat-pair conclusion.

## D · FAIL

The fixed-budget AUC margin misses all six target-seed checks. Like AUC falls 0.0204–0.0239 below independent, and throughput misses in three of three seeds. Logloss and the two storage thresholds pass. The 192 angles add 786 serialized bytes to native. Independent models cost 182,348 more bytes than Mirror, but ordinary MMoE already saves 183,134 bytes. The saving versus two models comes from sharing. The incremental rotation provides no storage gain.

## C · Strongest alternative explanation

The native gates, paired gain or rank-one weights can already alter the mixtures or expert responses. On the **mean bytes, throughput and two AUC axes**, paired gain dominates Mirror. This dominance is specific to the chosen axes and seed average. It does not hold for every individual seed, or imply that gain wins like AP. Setting the learned angles to zero shows some click-specific utility within the fitted network. Comparing separately trained controls shows that this utility does not buy a better overall frontier.

## Supplemental diagnostics

These analyses were specified after evaluation began. They have no weight in the locked verdict.

For 1,000 user clusters, the descriptive paired mean like AUC difference (Mirror minus rank one) is −.002788, with a normal 95% interval of [−.004067, −.001509]. The corresponding interval against native is [−.001385, +.000343]. Against paired gain the like difference is −.000979 [−.001757, −.000202]. The click difference against gain is −.000058 [−.000213, +.000097]. Shared items, temporal dependence and refitting uncertainty are outside these intervals. See [method](DIAGNOSTICS.md) and [all estimates](runs/diagnostics.json).


### How much of the latency is optional?

For a column vector x, rotating W x + b before ReLU equals (R W) x + R b. With the [two task matrices expanded](runs/folded.json), the maximum absolute logit error over the full holdout and all three seeds was 3.82e−6 or less. An interleaved repetition gave 609,306 QPS native, 243,049 eager and 556,998 expanded. Expanded throughput was 88.1–94.8% of native within seed, at 10,944 dense MACs per display. Precomputation took a median 54–57 μs per expansion across seeds. A self-contained expanded binary costs 208,514 B, up 18,410 B over the canonical Mirror. Alternatively the canonical 190,104 B payload can create a 38,400 B resident FP32 cache while retaining the original tensors. Those are two different deployment choices. Neither changes the quality finding.

### Where is private state useful?

[AM-02](PRIVATE_DIAGNOSTIC.md) reran the two **development** seeds on the original early dates. The four endpoint binaries for native and independent matched the original hashes. The two intermediate variants change only the sharing of the encoder or the affine expert weights, with the same three epochs. These data are separate from the out-of-time table above.

| Private component | Click AUC | Like AUC | Bytes | Dense MACs | QPS | Fit s |
|---|---:|---:|---:|---:|---:|---:|
| Neither | .770194 | .880416 | 189,318 | 6,336 | 575,784 | 8.42 |
| Experts only | .769395 | .885264 | 208,576 | 10,944 | 513,135 | 9.10 |
| Encoder only | .770334 | .900436 | 353,204 | 10,944 | 499,907 | 10.04 |
| Both | .769515 | .901984 | 372,452 | 10,944 | 495,549 | 10.31 |

**Fact.** Relative to native the like AUC increases by .004848 for private experts (+19,258 B), .020020 for private encoders (+163,886 B) and .021568 for both (+183,134 B). The interaction is negative on like AUC in both seeds (−.003444 and −.003157). [Per-seed data](runs/private_development.json).

**Interpretation.** Making the input embeddings task-specific recovers about 93% of the mean development like gap at about 89% of the extra storage. The gains are subadditive at this budget. The experiment localizes a larger part of this gap to the inputs than to the expert weights. It does not identify which field or how many rows must be private.

**Hypothesis for a separate test.** The sparse like objective may need task-specific information about certain IDs that is hard to express through a task gate downstream of shared, hashed embeddings. Alternative explanations include gradient interference, hash collision patterns and unequal progress within three epochs. These remain open.

## Verification

The [primary check](VERIFICATION.json) restores every binary byte-for-byte and reproduces both logits exactly on all later examples. The independent reducer covers 69 pairs of target metric sets across main, repeated, new and intervened predictions. The largest absolute metric discrepancy was 3.34e−16 or less. The [supplement check](SUPPLEMENT_VERIFICATION.json) records diagnostics separately. Six unit tests pass. The frozen implementation is at `55fb0afdbcf32785134207f328cf0bf22f260b4c` and the pre-audit freeze is at `cb1cfdb8ffa93dd4f6ff8af280fa0330527201ee`.

## U · Remaining uncertainty

One sampled standard exposure stream and one time split cannot show generalization to independent environments, causal user responses or an improvement in production serving. Eager throughput depends on the implementation. There is no near-convergence or fixed-byte capacity claim. A fully private model uses more state and its accuracy alone cannot establish a minimum amount of private state. The original source-feasibility block is retained under [initial_feasibility](initial_feasibility/STATUS.md).
