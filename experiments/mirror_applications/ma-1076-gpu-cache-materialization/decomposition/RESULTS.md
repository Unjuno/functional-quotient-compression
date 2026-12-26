# MA-1076 AM-01 · What made stored vectors faster?

## H · Hypothesis

Use the same 1,024 hot IDs throughout. If eliminating repeated item generation is important, decoding only misses should outperform generating every row and selecting final vectors afterwards, even for unchanged DHE. A competing explanation is that computing sines and cosines dominates.

## T · Facts

After [the primary CPU test](../RESULTS.md) we committed a [timing plan](PROTOCOL.json) in `9f3ecfbe`. G/H use the same trained predictors, observations and core 0. For each of six blocks, seven methods and seven batch sizes, run 192 chronologically spaced windows in shuffled then reversed method order. The 112,896 timed calls follow 16 warmup windows per size. Each ratio uses summed wall time. The criterion for a sustained gain is speed ≥1.05× in every panel-seed at a size and every larger tested size. All 42 file and prediction hashes replayed. The maximum change from the direct score was 2.39×10⁻⁷ or less. No new quality data.

| Comparison | 1 | 64 | 128 | 256 | 512 | First sustained batch |
|---|---:|---:|---:|---:|---:|---:|
| DHE stored / direct | .711–.941 | .851–1.156 | .956–1.177 | 1.156–1.279 | 1.203–1.269 | 256 |
| DHE stored / full generation + lookup | .807–.976 | .996–1.209 | 1.128–1.261 | 1.253–1.380 | 1.289–1.358 | 128 |
| Rotation stored / full generation + lookup | .777–1.253 | .732–1.302 | 1.188–1.244 | 1.218–1.346 | 1.299–1.403 | 128 |
| Rotation stored / angles | 1.018–1.315 | .834–1.419 | 1.261–1.418 | 1.369–1.507 | 1.396–1.590 | 128 |
| Precomputed sin/cos / angles | .900–1.128 | .965–1.157 | .965–1.195 | .974–1.061 | .981–1.049 | None |
| Full generation + lookup / angles | .940–1.412 | 1.066–1.311 | 1.059–1.164 | 1.047–1.169 | 1.030–1.152 | None |

Values are ranges over paired panel-seed QPS ratios. [Full thresholds](runs/thresholds.json) include batch 8 and 32. Direct DHE uses 39,409 B. The angular form uses 76,457 B, precomputed trigonometric values 109,589 B and final-vector forms 109,583 B for full generation plus lookup and 109,399 B for miss-only decoding. The two terminal-vector forms have equal resident numeric state. At batch one, DHE stored/direct was .706–.915 on hits and .612–1.002 on misses. These small-window timings include runtime overhead.

## D · Descriptive CPU result

Both generators show a sustained saving from suppressing redundant decoder rows at batch 128 in this schedule. Against *uncached* DHE the first sustained improvement is at 256. A trigonometric table alone did not meet the threshold. The rotation adds no demonstrated quality advantage from being materialized.

## C · Interpretation

This pattern implicates a trade between dynamic index handling and unnecessary generator work. At low volume the selective path can lose even on hits. Its gain at large volume transfers to DHE. A static replacement table also provides the same deployed representation. These results do not identify kernel-level cost shares.

## U · Limitations

Only these sizes, hit distributions, runtime and CPU were measured. Reversing call order mitigates some drift. No steady-state production trace, GPU counters, fitted crossover curve, or new validation cohort. The timing gate in the original run remains unchanged.
