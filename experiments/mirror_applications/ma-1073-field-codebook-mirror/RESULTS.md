# MA-1073 · Do shared QR fields need rotations?

**D · FAIL for the registered field rotation.** Both fields can use one physical pair of QR tables. On these data a freely trained block readout recovers the observed gain over a plain diagonal interaction. The rotation is well below independent QR multiplication and TT4 at similar or fewer bytes. A separate, lossless re-encoding changes the amount of space saved by ordinary sharing. [Interactive comparison in Japanese](EXPLORER.html) · [AM-02](packaging/RESULTS.md)

## H · Hypothesis

A 16-angle field view should recover differentiated user and movie behavior from shared QR tables. The [registered test](PROTOCOL.json) requires at least .005 overall AUC above the strongest matched or compact control in **each** panel and seed, good support for known pairs and field-use deltas, near-full BCE, at least 15% storage saving and at least 80% of the comparator's throughput. Quality near a full table alone would not identify the contribution of the coordinate.

## T · Facts

The [ML-1M pilot](initial_feasibility/STATUS.md) stays separate. [AM-01](AMENDMENTS.md) uses real, later MovieLens 32M observations. E and F have disjoint user groups, dates and no overlap of user groups with MA-1072 A–D. Movie keys can recur. The target is a rating of at least 4 among observed ratings. There is no negative sampling. Unknown fields receive the mean vector over distinct training keys. Each model pays for its sorted keys, all arrays, fallbacks, any hash coefficients, schema and reconstruction metadata. All byte totals below are measured file sizes.

| Panel | Training | Train events | Development | Audit | Audit events | Both known | Movie only |
|---|---|---:|---|---|---:|---:|---:|
| E | 2004–05 | 246,842 | 2006 H1 | 2006 H2 | 46,719 | 5,458 | 38,037 |
| F | 2008–09 | 172,173 | 2010 H1 | 2010 H2 | 38,713 | 4,755 | 30,499 |

The two development seeds 107320 and 107321 chose epochs by mean BCE for each of 37 methods and the best overall AUC among the six rotations. [Development](runs/development.json) chose `alias.matched.rotate` at five epochs. Commit [162c97e4](https://github.com/Unjuno/functional-quotient-compression/commit/162c97e408adfe9e7178b08277cb3596560d0998) records the [freeze](FREEZE.json) before July–December audit access. All 37 methods ran on seeds 107330–107332 in each panel. There were 216 trained models and six empirical priors, plus six exports of the selected trained interaction as blocks without additional fitting. AM-02 separately times the same trained files. No packing result affects the primary decision.

### Quality, actual bytes and compute

Each pair of numbers is E / F. QPS is the mean per-seed rate in millions of predictions per second for a 512-row batch. Times cover raw input keys through logits. Full results include all methods and slices, updates, examples, MAC proxy, additional operations, training time, per-model p50/p95 and both SHA-256s in [RESULTS_CORE.csv](RESULTS_CORE.csv). [Panel means](runs/summary.csv) · [Detailed record](runs/audit.json)

| Deployment | Bytes | Overall AUC ↑ | Known-pair AUC ↑ | BCE ↓ | M rows/s ↑ |
|---|---:|---:|---:|---:|---:|
| Full | 575806 / 696778 | .712800 / .658144 | .686591 / .628353 | .620328 / .657988 | 1.614 / 1.875 |
| Independent QR sum | 50699 / 59031 | .609531 / .594385 | .589964 / .580588 | .675027 / .680520 | 1.592 / 1.468 |
| Independent QR product | 50699 / 59031 | .679900 / .635535 | .643868 / .610783 | .641921 / .668329 | 1.616 / 1.662 |
| TT4 | 42241 / 49581 | .675279 / .646007 | .629992 / .641585 | .644826 / .663035 | .769 / .834 |
| TT8 | 57603 / 65423 | .700089 / .673677 | .671171 / .697496 | .631029 / .650764 | .470 / .480 |
| DHE | 73535 / 80651 | .709891 / .680544 | .697647 / .718699 | .625686 / .648846 | .183 / .190 |
| Movie rate only | 56344 / 71480 | .718316 / .684046 | .691774 / .710773 | .615058 / .639426 | 3.625 / 3.640 |
| Shared compact, disjoint ranks | 46756 / 55090 | .617166 / .606270 | .596962 / .608557 | .672479 / .677787 | 1.495 / 1.467 |
| Matched alias, plain | 50658 / 58990 | .605371 / .594203 | .564552 / .603293 | .677092 / .682101 | 1.279 / 1.628 |
| Matched alias, gain | 50742 / 59074 | .605607 / .594384 | .564720 / .603618 | .676893 / .681950 | 1.328 / 1.247 |
| Matched alias, FiLM | 50937 / 59269 | .618481 / .606758 | .568665 / .620167 | .672619 / .679548 | 1.274 / 1.394 |
| Matched alias, block | 50723 / 59055 | .618901 / .607583 | .571570 / .621625 | .673013 / .678394 | 1.331 / 1.218 |
| **Matched alias, rotation** | **50744 / 59076** | **.618494 / .607414** | **.570151 / .620016** | **.673151 / .678464** | **.961 / .923** |
| Same rotation folded into blocks | 50723 / 59055 | .618494 / .607414 | .570152 / .620016 | .673151 / .678464 | 1.308 / 1.313 |

The matched alias uses 245 / 264 physical rows, equal to the sum of independent QR rows. It maps 1,505 / 1,392 user IDs and 6,946 / 8,838 movie IDs into 1,505 / 1,392 shared address pairs across fields. There are no collisions within either field. Just 0 / 2 audit events directly join equal-ranked known keys. This slice is too small for a useful metric. Sharing a vector across roles also affects predictions for *different* ranks. Separate offsets remove cross-role address equality. Partial sharing keeps the quotients private. The most compact alias uses 167 / 189 physical rows.

The selected fit pays 86 bytes above plain sharing, comprising 64 angle bytes and 22 bytes of additional metadata. It used 605 / 425 updates with 1,234,210 / 860,865 training examples and mean training time 2.96 / 2.20 seconds. The equally sized learned block used the same updates and 2.34 / 1.62 seconds. Plain used 242 / 170 updates, independent QR product 1,210 / 850. Total time inside the 222 fit timers was 522.09 s. Hardware was a single PyTorch thread on an Intel Xeon Platinum 8573C. Development ran in parallel processes. Deployment used one process. Timing variation is material. See [repeated measurements](packaging/TIMING_CHECK.json).

### Registered gates and conditional intervals

- The strongest compact alternative was QR product twice and TT4 four times. The selected view lost .03344 to .06844 AUC. Its best margin against even the four same-geometry heads was +.00007. The .005 criterion passed 0/6 times.
- Near-full known-pair AUC passed 1/6, field-use similarity 0/6, speed 5/6, storage 6/6 and BCE 0/6. Across all methods only the movie prior met the joint absolute storage and loss criterion 6/6. No plain sharing layout passed every test versus independent QR sum in AM-01.
- Replacing just the user by the field mean on known pairs changed rotation BCE by −.02221 / −.00402. Replacing just the movie changed it by −.00132 / +.00873. For full the changes were −.00977 / −.01562 and +.03896 / +.01480. These are interventions on predictions, not measurements of independent stored functions.
- With two-field methods only, the observed [storage–AUC frontiers](runs/frontiers.json) are TT4, QR product, TT8, DHE and full for E and TT4, TT8 and DHE for F. Storage–BCE gives the same sets. DHE gives the highest mean known-pair AUC in both panels, at lower speed than the table lookups. With a single movie field allowed, its empirical rate has the highest mean overall AUC and lowest mean BCE in both panels.

The table gives rotation minus reference BCE with 95% percentile intervals. Average loss over the three seeds per event, then resample users 2,000 times with common weights in each panel. A negative difference favors rotation. The intervals condition on the fitted models and chosen observations.

| Comparator | E (560 users) | F (559 users) |
|---|---:|---:|
| Plain | −.003942 [−.006147, −.001443] | −.003637 [−.005505, −.001689] |
| Free block | +.000138 [−.000095, +.000378] | +.000069 [−.000307, +.000436] |
| Independent QR sum | −.001876 [−.005157, +.001594] | −.002056 [−.007446, +.004280] |
| Full | +.052823 [+.045938, +.059873] | +.020476 [+.014543, +.027642] |

## C · Counter-hypothesis and interpretation

A non-diagonal interaction can explain the gain against plain sharing. In the 16-dimensional GMF head each pair contributes `uᵀ Rᵤᵀ diag(h) Rᵢ i`. Two coefficients and two angles parameterize the same matrix class as a free 2×2 block. Both begin at the same diagonal map and embedding initialization. At the same five epochs the block matches the measured improvement. Folding the already learned rotation removes the trigonometric operations, keeps the same number of scalar values, saves 21 bytes of schema and changes no logit by more than 4.77×10⁻⁷. All six folded deployments were faster in AM-01. This is an implementation opportunity for this head.

The plain vs rotation comparison also changes epochs. On development at two epochs, matched plain, block and rotation had AUC .627269, .640861 and .640908. QR product rose from .529325 to .681405 from two to ten epochs. Results reflect model class **and** finite-budget optimization. Most audit users were absent from training. The movie-only predictor and the field interventions caution against equating two distinct roles with two useful independent functions.

## U · Scope and checks

No independent capacity conclusion. No claim about all QR heads, learned addresses, demographics, multi-hot inputs, real serving or optimized GPU TT-Rec. No cross-service replication. [Verification](VERIFICATION.json) checks the committed freeze, re-estimated predictor bytes and prediction hashes, temporal separation, independently recomputed AUC, BCE, replacement deltas, support, addressing, confidence intervals, thresholds and generated tables. [Reproduction and sources](README.md).
