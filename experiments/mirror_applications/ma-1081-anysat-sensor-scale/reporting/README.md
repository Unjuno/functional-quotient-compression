# Comparing the two AnySat probes

The reporting layer reads archived metrics. It has no training or selection path. Run from the MA-1081 directory with Python 3.12 after scoring both datasets and recording the preregistered diagnostics.

```sh
python -B reporting/latency.py --record
python -B reporting/latency.py --flood --record
python -B reporting/latency.py
python -B reporting/latency.py --flood
python -B reporting/tables.py
python -B reporting/screen.py
```

The screen test uses Playwright and Chromium. Open EXPLORER.html offline. The two TABLES.md files give results separately for five-class crop segmentation and binary flood mapping. They have different benchmarks, training sets and measured bytes. A change in task, sample size and head geometry prevents interpreting between-dataset differences as a causal effect of sensor transfer.

## Timing sensitivity

Added after the S1 timing trace was available. The registered decision uses the ratio of the two median elapsed times. LATENCY.csv also shows the median and quartiles of per-round time ratios and counts strictly faster rounds. Ratios below one mean a shorter time. Relative MAD is median absolute deviation divided by the median for each method. Rounds interleave methods in rotating order. Members of a round run at different instants, and rounds share the same batch of four inputs. The quartiles describe variation and do not estimate statistical uncertainty across sites. All timings include the operations in their own window. The full trace includes the encoder, except that the encoder-only row omits the classifier. Head times use precomputed features. The model payload always includes its encoder.

The contrast in the full window is against the native probe. Head-only comparisons use the registered common contrast for PASTIS-HD and direct contrast for Sen1Floods11. No timing diagnostics alter thresholds or replace the original traces. Shared host scheduling, occasional light reporting work and process interruptions outside completed windows limit portability. No competing model training ran during the primary inference benchmarks.
