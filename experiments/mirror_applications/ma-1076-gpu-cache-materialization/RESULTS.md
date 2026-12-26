# MA-1076 · Static materialization of generated movie views

## D · NOT ESTABLISHED for the GPU claim

No accelerator bandwidth, cache misses, VRAM or native TT-EmbeddingBag comparison was measured. See [device evidence](DEVICE.md). The prespecified **CPU conversion test passed 6/6**, while **the joint CPU rotation test failed 6/6**. Conversion trades bytes for speed while preserving predictions. Simple alternatives can use the same cache. A separate [timing decomposition](decomposition/RESULTS.md) tests the mechanism.

## H · Hypothesis

At fixed train-only coverage, store the output of a small private rotation instead of repeatedly decoding the item and applying its angles. At batch 512 recover at least 15% throughput, preserve scores, keep P99 within 10% and use at most twice the lazy bytes and less than full tables. For a view benefit also beat equal-coverage bias, gain, private replacement, ordinary DHE and eligible compact native methods in AUC by ≥.003, retain BCE within .001 and achieve ≥80% of the winning control's QPS. [Registered protocol](PROTOCOL.json)

## T · Facts

We use two disjoint MovieLens 32M user and time panels G and H. They are separate from MA-1072/73 panels A–F. A positive label is an observed rating ≥4. User and movie IDs are the only inputs. Sort training movies by decreasing count then ID, set aside the same top 64, 256 or 1,024 for every operator. The intervention acts after a shared DHE decoder before a fixed generalized matrix factorization (GMF) interaction. Each hot movie has eight angles acting on a 16-vector. The static form stores 16 terminal coordinates and discards the angles. All users and every movie miss still require the generator.

| Panel | Year | Jan–Jun training | Jul–Aug dev | Sep–Dec audit | Audit users | Unseen movie events | 1,024 hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| G | 2007 | 50,047 | 14,632 | 20,388 | 353 | 1,351 | 13,728 |
| H | 2017 | 83,845 | 25,691 | 44,278 | 548 | 3,140 | 27,993 |

The [development results](runs/development.json) used seeds 107620/107621. A [checkpoint callback correction](AMENDMENTS.md) reproduced all 100 epoch metrics and 16 DHE hashes before final access. We chose each base's epoch by mean BCE and K by development rotation AUC (.667727, .669227, .673149). [Freeze](FREEZE.json) committed as `93556a70a3340bd34331cce28147361bd975dd5d` before reading late labels. K=1024 and fresh seeds 107630–107632. All budgets ran. Each block had 7 bases including one empirical prior, 12 private fits and 15 conversions. Audit wall time after extraction was 269.20 s on one pinned CPU thread, Intel Xeon Platinum 8573C. [Results](RESULTS_CORE.csv) · [Trace](runs/latencies.json) · [Pairing](runs/paired.csv) · [Frontiers](runs/frontiers.json)

### Main quality and serving comparison

Each pair is G / H averaged over seeds. Rates are thousands of predictions per second on 512-row batches. All files are self-contained. The key arrays, rates, decoder, bias if present, normalization, hashes, header, stored terminal vectors and retained coordinates are charged. There is no service-side training cache. One label-free analytical MAC proxy is reported separately from measured time.

| Method at K=1024 when applicable | File B | AUC | BCE | Thousands/s |
|---|---:|---:|---:|---:|
| Full | 397916 / 712756 | .639420 / .650338 | .682489 / .683652 | 1678 / 1421 |
| TT8, CPU contraction | 43485 / 65528 | .650077 / .640637 | .664871 / .676775 | 449 / 443 |
| Movie prior | 42989 / 78037 | .680580 / .664484 | .641172 / .654460 | 2760 / 3357 |
| DHE | 39409 | .642904 / .608544 | .717930 / .736084 | 223 / 220 |
| DHE, stored | 109399 | .642904 / .608544 | .717930 / .736084 | 280 / 268 |
| Bias | 47783 | .648118 / .615017 | .714571 / .734210 | 214 / 201 |
| Gain | 76455 | .648873 / .614908 | .721632 / .743427 | 192 / 194 |
| Gain, stored | 109399 | .648873 / .614908 | .721632 / .743427 | 282 / 274 |
| Rotation | 76457 | .648705 / .614368 | .712603 / .732389 | 191 / 190 |
| **Rotation, stored** | **109399** | **.648705 / .614368** | **.712603 / .732389** | **280 / 272** |
| Private replacement | 109227 | .650310 / .615344 | .720551 / .742557 | 197 / 203 |
| Private replacement, stored | 109399 | .650310 / .615344 | .720551 / .742557 | 278 / 264 |

Rotation has lower mean BCE than the private replacement or gain in both panels. It has lower mean AUC than both of those controls. The strongest eligible comparator per block was TT8 five times and replacement once. The rotation's AUC margin over it ranged from −.04365 to −.00096. The joint CPU test passed zero blocks. Neither form of the rotation is on the two-field mean storage–AUC or storage–BCE frontier. The one-field prior gives the best mean overall AUC and BCE in both panels. These are conditional ratings at short histories.

### Generating only misses

Direct rotation at K=1024 consumes 74,716 B of numeric arrays. The terminal-vector file uses 107,484 B of arrays. The serialized increase is 32,942 B (+43.1%). In G the DHE rows fall from 40,776 to 27,048, in H from 88,556 to 60,563. All decoder rows incur integer hashes, three layers of normalization and Mish in addition to matrix multiplies. The average linear MACs per prediction change from 16,912 to 11,224 / 11,571. Terminal-vector lookup replaces dense masked rotation. Full-file serialization cost, conversion time and latency are separate columns.

G/H DHE used 500,470 / 838,450 examples over 250 / 410 updates. The K=1024 private fit used an additional 109,044 / 165,072 examples over 54 / 81 updates. For rotation, mean fit time including the shared base was 5.479 / 8.247 s plus the separately recorded shared embedding and selection passes. The terminal conversion took 2.90 / 3.79 ms on average. Dividing conversion time by saved time per prediction at batch 512 gives an illustrative break-even of 1,406–3,343 requests, excluding disk I/O and cache replacement.

| Hot budget | Terminal file B | G / H audit hit fraction | Batch 512 rotation speed ratio, range | Batch 512 plain DHE ratio, range |
|---:|---:|---:|---:|---:|
| 64 | 44115 | .148 / .128 | 1.100–1.204 | .951–1.077 |
| 256 | 57173 | .368 / .334 | 1.191–1.349 | 1.044–1.161 |
| 1024 | 109399 | .673 / .632 | 1.365–1.582 | 1.179–1.293 |

Each timed path used the same 192 evenly spaced chronological windows per batch and seed with 16 warmups, random interleaving and no discarded observations. Windows can overlap. In the 512-row trace the respective hit fractions at K=1024 were 66,392/98,304 and 62,215/98,304. They are software lookups. For K=1024 the rotation's mean batch P95 changed from 4.942 / 4.950 ms to 4.019 / 3.672 ms. Mean P99 changed from 5.162 / 5.363 ms to 4.411 / 4.393 ms. The six P99 ratios were .783–.869. At batch one, stored DHE was .660–.939× direct DHE. Rotation was 1.015–1.389× its direct form but its P99 ratio ranged from .644 to 1.365. Latency percentiles are sensitive to scheduling. Raw traces, individual P50 and P95/P99 and rates are retained.

## C · Strongest counter-hypothesis and interpretation

All four 16-vector forms have equal deployed size, including ordinary DHE and an unrestricted replacement. A speed ratio against the direct implementation can reflect the expense of its own baseline. For example, the direct rotation executes even on misses before masking. In the separate [AM-01](decomposition/PROTOCOL.json) experiment, skipping unnecessary generator rows beats computing all rows and then gathering by ≥5% in every paired block at sizes 128, 256 and 512. This also happens for unrotated DHE. Precomputing sine and cosine alone did not deliver a sustained benefit. These observations support a batch-dependent computation and lookup trade-off. They do not demonstrate an independent pool of logical experts or a larger model capacity.

## U · Open evidence and verification

The [verifier](VERIFICATION.json) checks all 204 regenerated binary files and prediction hashes, 1,836 independently reduced slice scores, 612 timing series, 117,504 timed windows, hit counts, selection and decision. The maximum logit difference between converted and source forms is 2.39×10⁻⁷ or less. The largest absolute BCE change was below 8×10⁻¹² and AUC changes were zero. Timing observations are reduced without claiming the clock is reproducible. The two periods belong to one service. No optimized native TT GPU kernel, evolving cache policy, counter access, cross-service transfer or near-convergence test. The separate [GPU requirement](DEVICE.md) remains open.
