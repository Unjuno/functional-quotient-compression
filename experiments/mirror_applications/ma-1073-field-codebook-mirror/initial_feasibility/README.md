# MA-1073 — Field-wise codebook Mirror

**H:** Shared low-dimensional categorical codes plus a field-specific Mirror view can preserve rating quality at lower serialized bytes than independent field tables and beat the same shared decoder and a simple field gate.

**T:** MovieLens 1M GMF with user, item, demographic, ZIP-prefix and multi-hot genre features. Prior MA-1063/1064 audit pairs excluded; chronological split. Development-only DEV-01 used a deterministic 10% train/dev subsample, seed 107300, one epoch. Compared independent embeddings, QR-style partitions, shared code decoder, diagonal gate and Mirror.

**D:** NOT ESTABLISHED. Shared code reduced pilot state bytes, but Mirror was essentially tied with shared baseline and did not beat simple gate. This short-run signal is not capacity evidence.

**C:** Shared parameterization and short-budget learning efficiency explain the gain; simple gate matches Mirror.

**U:** Full dev convergence, per-field ablation, matched-byte frontier, inference latency, exact round-trip serializer, and fresh seeds. See STATUS.md.
