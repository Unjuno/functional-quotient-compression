# MA-1073 · AM-02 · Paid ID indexes

[Protocol](PROTOCOL.json) · [Measured block times](runs/benchmark.json) · [All files](RESULTS_CORE.csv) · [Per-panel means](runs/summary.csv) · [Comparisons](runs/checks.csv) · [Counts](runs/counts.csv) · [Verification](VERIFICATION.json)

**H.** Does the observed storage saving from a shared codebook depend on the representation of the field dictionary? A lossless change to rank storage should leave every score unchanged. The separate 10% storage and 80% throughput comparisons target ordinary independent QR-add with the same index format.

**T.** Use every model of [AM-01](../PROTOCOL.json) and all its observations. There is no new training or confirmation set. Each method receives four representations.

- Native sorted signed 32-bit keys and the original PyTorch lookup.
- Direct normalized unsigned sorted offsets in 16 or 32 bits. Use the first training key and the greatest common divisor of differences as the origin and step. Check support exactly, including off-grid keys.
- Direct packed 64-bit words with rank prefixes. For each requested ID, check membership, then count bits below the requested bit and add the paid prefix. The same normalization applies.
- Base-128 gap encoding for storage. At load time recover the original sorted 32-bit arrays for the native path.

The two direct modes use a small compiled C++ lookup and no full dictionary during prediction. The loader temporarily reconstructs the file for identity checking. Numeric resident bytes include all persistent inference tensors and index arrays per deployment. The on-disk count also includes schema and framing. Temporary loading space, Python object overhead, executable code and runtime scratch are excluded. Throughput comparisons against native mix representation and lookup implementation changes. The separate no-stride measurements charge files with the same fields but a step of one.

**Reproduction.** First run [the parent replay](../README.md) to rebuild the original binaries. Use the same environment plus a C++17 g++ compiler and x86-64 POPCNT support. From the parent directory run the following. The verification regenerates files from the rebuilt parent weights in memory and checks disk files when present. Recreating the original timing samples is not a prerequisite for replay.

```sh
python -B -m unittest discover -s packaging/tests -v
python -B packaging/source/pack_report.py --check
python -B packaging/source/validate_pack.py
```

The original deployment command was `python -B packaging/source/bench.py`, which refuses to replace a recorded benchmark. A file in the private cache holds each complete serialization. The persisted evidence is its exact length and SHA-256, all per-call timing observations and the original logit hash. The ID distribution is peculiar to these training slices. The evidence does not establish memory bandwidth, production or accelerator performance.

A [separate sensitivity test](TIMING_CHECK.json) compares the dominant paths again under pinned CPU affinity. Run `python -B packaging/source/stability.py` from the parent directory to verify the original paired sample order and recompute the reported quantiles. The fresh timing command used `--measure` on the original exports before the timing file existed. Its per-block scores are kept separate from the first run.
