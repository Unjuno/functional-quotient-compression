# MA-1076 AM-01 · Isolating the cost of cache misses

[Plan](PROTOCOL.json) · [Results](RESULTS.md) · [Verification](VERIFICATION.json) · [All observations](RESULTS_CORE.csv)

Reuse the six verified models for K=1024 and the source DHE from [the primary experiment](../README.md). This is a deployment-only reuse of the observations. The same final vectors either replace generated rows after a full forward or are only generated on misses. The precomputed version stores sine and cosine as 16 floats per selected ID. No learned state is fitted. The original four direct files use their original codec. The three new operators wrap the paid cache format in an explicit header. The check program decodes all 42 files from disk or regenerates them from the original rebuilt binaries and compares hashes and logits.

After parent reproduction, run `python -B decomposition/source/analyze_paths.py` from the parent directory with the same environment. The original `python -B decomposition/source/measure.py` invocation refuses to overwrite a measured trace. It needs Linux CPU affinity and the reconstructed parent files. [Raw samples](runs/paired.json) contain time and per-window hot counts, no movie or user IDs. [Ratios](runs/speed.csv) include ratios of total throughput and paired medians. Thresholds use the first of these. The untrained device preflight is unrelated to the CPU path.
