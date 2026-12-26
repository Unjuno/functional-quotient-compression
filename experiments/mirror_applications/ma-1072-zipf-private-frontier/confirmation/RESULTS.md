# MA-1072 · AM-03 · Who should receive a hash embedding?

## H · Hypothesis

Keep a shared DHE decoder. At the same training budget, classify a user as known from the training keys only. Return the average representation of distinct training users for a missing key. At a cost of at most 10% more serialized state, does this improve future logloss by ≥.015 and AUC by ≥.01 on every panel and seed while keeping ≥70% of raw DHE throughput, preserving known scores exactly and beating a universal mean on each panel? The [preregistration](PROTOCOL.json) separately asks whether this beats both the full model and an item prior, and whether an item rotation adds anything over equal-support bias and gain.

## T · Facts

We fixed the [AM-02 learning settings](../FRESH_FREEZE.json) and [AM-03 code and seeds](FREEZE.json) in commit `24695bb4ac8e00bbdac4edb3efb782a7f496d59f` before opening C/D labels. Each user belongs to one group by ID modulo 12. Date windows, user groups and seeds 107240–107242 are disjoint from A/B. Movies may recur. The target is rating ≥4 conditional on an observed MovieLens 32M rating. No C/D tuning. No entries in either six-month gap were used.

| Panel | Training | Later evaluation | Train rows | Audit rows | Audit users | Rows with absent user |
|---|---|---|---:|---:|---:|---:|
| C | 2011–12 | 2013 Jul–Dec | 120,836 | 22,979 | 422 | 18,313 (79.7%) |
| D | 2021–22 | 2023 Jul–Sep | 176,330 | 24,216 | 393 | 18,960 (78.3%) |

Each block used the same train and audit rows for 15 configurations. The DHE, direct and TT8 GMF models use 6, 3 and 10 epochs. The three private methods use exactly the same 2,048 train-only item keys with 1–5 events, ranked using the training prefix and suffix. They have three further local epochs. The unknown-user policy has no optimizer steps.

### Results averaged over the three initializations within each panel

Smaller BCE is better. QPS is the mean of the three directly timed rates, in thousands of rows per second. All raw records, including head, cold, warm tail and allocated slices and the full compute breakdown, are in [RESULTS_CORE.csv](RESULTS_CORE.csv) and [audit.json](runs/audit.json).

| Predictor | Bytes C / D | BCE C / D | AUC C / D | kQPS C / D |
|---|---:|---:|---:|---:|
| Raw DHE | 39,409 / 39,409 | .684996 / .697245 | .635456 / .647302 | 221 / 193 |
| DHE, mean for all | 39,824 / 39,824 | .670250 / .682990 | .631325 / .637548 | 436 / 319 |
| DHE, zero if absent | 41,853 / 41,851 | .675521 / .679135 | .575540 / .566677 | 210 / 191 |
| DHE, frequency-weighted mean if absent | 41,922 / 41,920 | .649189 / .655863 | .666465 / .662706 | 215 / 189 |
| DHE, distinct mean with integer list | 44,591 / 45,427 | .645591 / .658623 | .670715 / .668325 | 230 / 197 |
| **DHE, distinct mean with bits** | **41,920 / 41,918** | **.645591 / .658623** | **.670715 / .668325** | **187 / 186** |
| Direct tables | 720,374 / 1,286,884 | .651719 / .657703 | .674935 / .671394 | 1,667 / 1,292 |
| TT rank 8 | 66,681 / 103,526 | .629736 / .658668 | .695105 / .674030 | 471 / 401 |
| Smoothed item rate | 75,741 / 140,719 | .639385 / .647567 | .685103 / .675402 | 3,281 / 2,861 |
| Item bias with bits | 58,486 / 58,484 | .644982 / .658115 | .671733 / .669046 | 203 / 171 |
| Item gain with bits | 115,831 / 115,829 | .645248 / .658342 | .671270 / .668788 | 208 / 174 |
| Item rotation with bits | 115,833 / 115,831 | .645066 / .658029 | .671565 / .669137 | 196 / 167 |

**Mechanism.** Known-user losses are .592925 and .612106 with or without membership. Every known logit is bitwise identical. Unknown-user loss changes from .708455 to .659010 in C and from .720847 to .671519 in D. A universal mean yields the same unknown logits, but raises known-user losses to .714365 and .724368. A simple item prior is especially strong on unknowns (.632771 and .644456), and weaker on known users (.665344 and .658788). Counts and partitions are fixed before inspection. Weighted and unweighted means trade places between C and D on BCE.

**Uncertainty.** Below is packed mean minus comparator BCE with paired user bootstrap percentile intervals (2,000 draws per panel, resampled clusters weighted by event counts, losses averaged across seeds before resampling). Negative favors the packed mean. This does not sample new fits, new movies or new services.

| Comparator | C Δ [95%] | D Δ [95%] |
|---|---:|---:|
| Raw DHE | −.039404 [−.055576, −.024370] | −.038622 [−.070554, −.007400] |
| Mean for all | −.024659 [−.035131, −.015132] | −.024366 [−.038014, −.013967] |
| Smoothed item rate | +.006207 [−.005232, +.016739] | +.011057 [−.007112, +.026712] |

**Cost.** The packed model contains the full original DHE, a 16-float mean, metadata, cohort residue and one bit per possible ID slot through the largest training bucket, including unoccupied slots. The compact bitmap depends on this study's one-in-twelve cohort. A general service would need to budget its own complete universe. The list and bitset yield identical logits for every query. Both codecs retain the two DHE evaluations, 16,912 MACs plus 128 hashes, 288 BN/Mish coordinates, interaction and membership work. The universal mean can skip user decoding. Mean base training times were 7.26 and 9.55 s, with 6.60 and 9.86 ms to create the extra packed state. These are standalone costs. Methods sharing a trained base do not require that many separate fits. CPU batch size 512, one thread, 8 warmups, 32 rotated repeats. Mean per-seed p50/p95 batch latency with bits was 2.21/4.14 ms and 2.34/4.87 ms. No raw-data IO or decoding of the saved files is in QPS.

## D · Interpretation

- **PROMISING for the simple fallback.** Each of the six comparisons passes. BCE falls by .02273–.04810, AUC rises by .01011–.04505, storage increases 6.37%, speed is 72.85–106.43% of DHE. The minimum AUC improvement barely crosses the threshold. A speed or gain guarantee outside these measurements remains open.
- **FAIL for the stronger personalization comparison.** Mean BCE exceeds the item prior in both panels and full tables in D. Both intervals vs prior include zero. TT8 has better mean AUC and QPS on both panels at higher storage.
- **FAIL for the item rotation.** Against the stronger matched bias or gain in each trial, tail AUC difference ranges from −.00215 to +.00111. Zero of six clear +.005. Rotations with bits use about twice the total storage of bias with bits. The original [MA-1072 decision](../STATUS.md) stays FAIL.

## C · Counter-hypothesis

Training membership identifies where the ID representation is supported. Simple pooling can remove unhelpful variation without learning extra functional capacity. Preserving DHE for known users improves on universal pooling, while the item prior remains competitive. No need for a rotation is established. The fitted model, optimizer, epochs and user identity are held constant for the membership interventions.

## U · Verification and open questions

[Independent verification](VERIFICATION.json) checks all 90 payload and logit hashes, 900 metric groups (maximum difference 3.34×10⁻¹⁶ or less), all six bootstrap comparisons and exact preservation outside affected rows. Four unit tests cover the bitset, list and split guard. The hypothesis concerns explicit ratings on two additional cohorts of the same service. Other unknown-user rates, more compact native policies, interactions with calibrated item priors, real traffic, hardware kernels and capacity at convergence remain open.
