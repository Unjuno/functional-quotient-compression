# A1 | Post-hoc projection folding diagnostic

After the primary result, test whether applying rotation to each projection once removes repeated transformation cost. Replay the frozen models without changing training or decision criteria. Require matching original payload hashes. Compare full logits within 1e-4 and median times of 101 paired warm decodes. Report extra materialized projection bytes, setup latency and serialized size if projections replace angles. No independent confirmation claim.

Run python source/folding.py from this directory. All six replayed Mirror payloads matched their original hashes. Maximum absolute logit difference was 2.93e-6 or less. Across six worlds the mean of paired medians was 117.20 microseconds per original call and 40.87 after folding. Mean setup was 87.49 microseconds for the projection transformation alone. The compiled model uses 5760 serialized bytes. Loading the 4608-byte original and retaining the generated projections costs an additional 1280 bytes of FP32 tensors if the original parameters remain resident. Allocator overhead and peak memory are unmeasured.

Repeated trigonometric transformations explain much of the measured overhead. A separate projection control already provides this representation. The primary decision and evidence pin remain unchanged.
