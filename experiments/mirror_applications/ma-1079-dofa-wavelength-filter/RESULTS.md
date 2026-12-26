# MA-1079 · DOFA wavelength filters

**D · NOT ESTABLISHED.** Native land-cover accuracy failed the prespecified 55% floor on both held configurations. The compressed orthogonal view also missed the required advantage over simple controls. The rejection of a Mirror-specific claim is independent of the decision to withhold a utility judgment on this weak reference.

## H · Hypothesis

A shared orthogonal transformation of a small filter bank can retain native DOFA accuracy on withheld bands, reduce storage and generation latency and exceed the best simple open-list control of comparable size by at least 0.5 percentage points on each panel. [Design](PROTOCOL.json) · [Freeze](FREEZE.json) · [Comparison in Japanese](EXPLORER.html)

## T · Facts

PA345 already conditions its weights on the input wavelength list. We took the official ViT-B/16 encoder and replaced the last 128-to-196,608 projection with eight shared filters, one orthogonal channel map and an affine coordinate decoder. All 12 blocks are frozen. A native ridge readout with penalty 0.1 was fitted on 1,760 of the 2,200 training places per seed. Validation used 400 distinct locations. Kernel calibration used 96 lists excluding neighborhoods of the three withheld centers. [Development](runs/DEVELOPMENT.json) selected rank 8 and the penalty before either test. Train and validation parity and a random-input 224 check gave identical patch tokens and pooled features to the upstream forward pass.

Test A has 705 sites over 110 half-degree cells, at least 7.36 km from the sampled training and validation sites. Its six bands include 705 nm. Test B has 743 sites in 94 separate cells, at least 10.74 km away, and includes 443 and 865 nm. Each list was evaluated with the same probe subsets, seeds 107911, 107912 and 107913. Means below average three probes on the same sites. The counts are images, not independent satellites.

| Generator | Generator B | Total B | A accuracy | B accuracy | A F1 | B F1 | A kernel error | B kernel error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 104,419,032 | 444,744,016 | .28274 | .40825 | .23645 | .40925 | .0000 | .0000 |
| Constant | 789,840 | 341,114,824 | .34090 | .29251 | .25503 | .22664 | .8214 | .7408 |
| Wavelength interpolation | 6,294,992 | 346,619,976 | .41371 | .49484 | .33969 | .49864 | .1785 | .5175 |
| Rank 8 | 9,264,976 | 349,589,960 | .40000 | .43069 | .32186 | .42416 | .0812 | .0832 |
| Rank 11 | 11,625,852 | 351,950,836 | .35745 | .39838 | .29337 | .40014 | .0483 | .0694 |
| Free channel map | 11,628,472 | 351,953,456 | .35556 | .40825 | .29139 | .40644 | .0490 | .0647 |
| **Orthogonal view** | **11,628,472** | **351,953,456** | **.39480** | **.42710** | **.31559** | **.42194** | **.0732** | **.0765** |
| Three exceptions | 11,624,432 | 351,949,416 | .40331 | .42485 | .32548 | .42227 | .0783 | .0704 |
| Independent rank 16 | 15,560,608 | 355,885,592 | .33286 | .40915 | .27365 | .40480 | .0380 | .0532 |
| Two-list catalog | 9,443,880 | 349,768,864 | .28274 | .40825 | .23645 | .40925 | .0000 | .0000 |

A common trunk, positional grid, normalization and metadata cost 340,294,016 B. Each classifier adds 30,968 B. The generators include all dynamic context tensors, codes, maps, biases or closed-list kernels as applicable. The six-band filter and bias tensors contain 4,721,664 B of FP32 values, counted separately as an in-memory representation. This does not measure allocator peaks. The compiled catalog required 0.133 s to generate offline for both configurations. It stored the exact filters and biases and reproduced the native features.

### Compute and timing

| Method | MACs per six-band generation | A / B generate ms | A / B batch of 16 ms | A / B images/s |
|---|---:|---:|---:|---:|
| Native | 235,581,696 | 29.53 / 28.42 | 497.33 / 500.63 | 32.17 / 31.96 |
| Wavelength interpolation | 1,179,648 | 4.46 / 3.52 | 531.81 / 467.84 | 30.09 / 34.20 |
| Rank 11 | 97,571,328 | 10.29 / 7.07 | 458.13 / 541.29 | 34.92 / 29.56 |
| Orthogonal view | 1,009,443,072 | 26.13 / 23.88 | 469.66 / 525.06 | 34.07 / 30.47 |
| Compiled | 0 | .013 / .012 | 454.28 / 557.11 | 35.22 / 28.72 |

Three CPU threads, FP32, normalized inputs. The medians above use 21 generator-only and nine batch calls after three warmups per entry. The rank-11 generator is 2.54× and 3.38× faster than the orthogonal view. The orthogonal view has 4.28× the main generator MACs of native while reading a much smaller parameter file. Its observed generation medians were 1.13× and 1.19× faster than native, and complete batch ratios were 1.06× and 0.95×. This leaves no consistent end-to-end speed gain. Batch p95 for the view was 669.49 and 577.22 ms. No bandwidth measurement or GPU result. The primary audit took 526.35 s, with zero gradient updates. Feature generation for the accuracy sweep reused a kernel within a list. A fresh generator call is included in every timed batch. See [all traces](runs/AUDIT.json) for clocks, training costs, confusion matrices and per-band errors.

### Decision and interpretation

- The view shrank generator storage by 88.86% and total storage by 20.86% relative to native. The simpler rank-8 method used 2,363,496 fewer bytes and achieved slightly higher accuracy on both panels.
- The orthogonal branch improved kernel fidelity over the rank-8 ablation, yet rank 11 and the equally sized free map achieved smaller kernel errors. More accurate filters did not consistently transfer to better classification by this frozen probe.
- Interpolation had the highest mean accuracy among eligible controls on both panels. Mirror minus interpolation was −1.89 percentage points on A (paired 95% interval −4.12 to +0.24) and −6.77 on B (−15.46 to +0.67). Both intervals include zero. These are descriptive intervals with 2,000 geographic resamples. The control was selected by its panel mean.
- [All gates](runs/DECISION.json) show both support and simple-control misses. The original native accuracy floor is retained. There is no basis for an adoption, capacity or independent-function claim.

## C · Counter-hypothesis

The frozen readout was fitted on a different set of eight bands. A compressed filter may shift outputs toward the readout's training distribution by accident. Wavelength interpolation was especially inaccurate on some unseen filters despite its classification scores. A diagnostic [AM-01](diagnostic/PROTOCOL.json) measures input and filter changes at identical locations. It was initiated after the A floor miss and contributes no new confirmatory sample.

## U · Limits and verification

Nominal wavelengths, single instrument family, possible overlap with unsupervised pretraining, limited resolution and a fixed probe. The two held panels differ in both geography and bands. [Verification](VERIFICATION.json) regenerated the 14 paid files and the train and development features byte-for-byte. All 20 original feature archives passed their hashes. First and last feature batches per panel and method replayed exactly. All saved scores matched. Independent metric replay on [60 rows](RESULTS_CORE.csv) differed by at most 4.45 × 10⁻¹⁶. Timing summary replay checks 600 raw calls. Thirteen tests passed. The [offline view](EXPLORER.html) was checked at 390 and 1280 pixels, both regions and all ten choices.

## Follow-up

[AM-01](diagnostic/RESULTS.md) reuses the same images and probe weights for a crossed list comparison. On A and B, eight-band accuracy reaches 68.09% and 68.87%. Switching to each primary held configuration costs 39.81 and 28.04 percentage points. On the A wavelength list, replacing only the 705 nm filter with the corresponding 740 nm filter adds 12.00 to 14.33 points across the three geographic samples. This large sensitivity makes the fixed single-list readout a serious alternative explanation. The [63-row audit](diagnostic/VERIFICATION.json) matches every predicted class by independent FP64 scoring.
