# MA-1073 · Lossless field index sensitivity

## H · Hypothesis

Make a compact shared QR table at least 10% smaller than independent QR-add in both panels by changing the **common** cost of both dictionaries. Retain 80% throughput and compare equal-output versions against their original scores. [AM-02](PROTOCOL.json) uses the same already-fitted models and user groups as [AM-01](../RESULTS.md). This supplement is descriptive.

## T · Facts

The selected rotation is held fixed. Every field ID, mean, learned tensor, QR divisor and coefficient remains recoverable. The origin and stride come from training keys alone. The stride is 12 in these user groups and 1 for movies. E and F were deliberately sampled by user residue. The following are actual file sizes in bytes and the corresponding numeric arrays resident during lookup. Each cell is E / F.

| Encoding | Paid bytes | Index data bytes | Resident array bytes | File if stride forced to 1 |
|---|---:|---:|---:|---:|
| Native int32 | 50744 / 59076 | 33804 / 40920 | 49744 / 58076 | 50744 / 59076 |
| Sorted offsets | 34184 / 56634 | 16902 / 38136 | 32842 / 55292 | 37194 / 59418 |
| Bitmap + prefix | 26484 / 32571 | 9190 / 14060 | 25130 / 31216 | 55235 / 61292 |
| Gap stream | 25765 / 28759 | 8471 / 10249 | 49744 / 58076 | 26356 / 29355 |

Normalize only after subtracting the minimum, check divisibility and reject absent positions. The bitmap uses rank within a 64-bit word plus a paid count of earlier members. The gap stream expands into the original sorted array for serving. The [implementation](source/pack.py) and [lookup](source/ranks.cpp) keep no full dictionary on direct bitmap and relative-offset paths after validation. Counts exclude temporary allocations, executable code and interpreter memory. The same full original binary is reconstructed before each serving test. All 912 deployment files cover 228 model exports × 4 encodings. The same 512-query batch is timed for all methods in a given panel and seed.

| Method | Gap file B | Bitmap file B | Mean AUC | Mean known-pair AUC |
|---|---:|---:|---:|---:|
| Independent QR-add | 25739 / 28733 | 26458 / 32545 | .609531 / .594385 | .589964 / .580588 |
| Shared offset compact plain | 21777 / 24773 | 22496 / 28585 | .617166 / .606270 | .596962 / .608557 |
| Selected rotation | 25765 / 28759 | 26484 / 32571 | .618494 / .607414 | .570151 / .620016 |
| TT4 | 17281 / 19283 | 18000 / 23095 | .675279 / .646007 | .629992 / .641585 |

## D · Descriptive result

On the original AM-02 timing pass, with both dictionaries gap-coded, ordinary offset compact sharing met the storage, QPS and quality thresholds against independent QR-add in all six blocks. The files are 15.4% / 13.8% smaller. QPS ratios ranged from .906 to 1.200. Relative storage stayed below .8651 even with stride forced to one. It also met the quality thresholds on the identical scores under the three other encodings. The bitmap passed storage, quality and throughput jointly in 5/6. With the original int32 format it missed the 10% storage target in both panels. None of the twelve compact rotation and encoding combinations crossed every hurdle in all blocks. [All comparisons](runs/checks.csv) · [Pass counts](runs/counts.csv)

The bitmap version of partial compact plain passed both speed and storage 6/6, quality only 3/6. Forcing the stride to one raises its worst relative size from .8784 to .9354. The same bitmap representation of the selected rotation is larger than native in both panels without stride normalization. Reported benefits of the bitmap are sample dependent.

## C · Interpretation

Storage depends on the paid namespace. Coding only the dictionaries makes the file saving from fewer shared table rows more visible. This is useful even for the plain model. TT4 remains smaller with higher mean overall and known-pair AUC in both panels, with additional contraction work. The field rotation earns no incremental claim. This analysis cannot upgrade the registered AM-01 FAIL.

## U · Limitations

No new observations. No optimized GPU kernel and no memory bandwidth measurement. Direct rank lookup is a different implementation from the original PyTorch sorted search. The gap mode only reduces the stored file. Absolute speed should be interpreted with the repeat below. [Reproduction](README.md) · [Validation](VERIFICATION.json)

### Timing repeat · AM-02-T

The gap path and the native path execute the same PyTorch model and use the same arrays after loading. In the first 48-call run, their QPS ratio varied from .426 to 1.720 in E and .567 to 1.416 in F across the 38 deployments. This provided a noise check on the implementation. The [technical repeat](TIMING_CHECK.json), committed at `0a9188a9` before retiming, fixed CPU 0 and timed 12 shuffled paired rounds per path on nine specified deployments in three formats. Each round includes one block of 32 forwards and a second block in reverse method order. That gives 768 calls per path, 124,416 timed 512-row forwards in all. No training took place concurrently. No measured round was excluded.

| Method | Native | Bitmap | Gap stream |
|---|---:|---:|---:|
| Offset compact plain | .909–1.047 | .884–1.019 | .907–1.036 |
| Offset compact rotation | .568–.610 | .444–.497 | .514–.577 |
| Partial compact plain | .930–1.052 | .892–1.069 | .879–.997 |
| Selected alias rotation | .537–.600 | .449–.539 | .502–.573 |
| Folded | .742–.861 | .639–.799 | .725–.797 |
| TT4 | .414–.478 | .364–.419 | .411–.467 |

Entries are the range over six blocks of the median paired round QPS ratio to **same-format QR-add**. The expanded/native ratios on 54 paired deployments had median .999 and range .849–1.088. Across all 18 paired fold comparisons to the **selected rotation**, ratios were 1.258–1.563. The offset compact plain gap result persists under this test. For its bitmap counterpart 6/6 median ratios exceed .8, whereas 5/6 original measurements did. Crossing one threshold in a repeat does not replace the first run. Remaining variation between identical implementations warrants caution close to a cutoff. [Raw times](runs/stability.json) · [Per-block estimates](runs/stability.csv) · [Counts](runs/speed_counts.csv)
