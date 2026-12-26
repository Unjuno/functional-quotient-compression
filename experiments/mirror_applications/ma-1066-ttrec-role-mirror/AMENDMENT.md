# MA-1066 · AM-01 · 2026-12-26 UTC

## H · Hypothesis

One input ID per bag must yield exactly N ordered rows for N IDs and all trainable components must reach the requested device. The original role-view hypothesis and gates remain in [PROTOCOL.json](PROTOCOL.json).

## T · Facts

This is a pre-fit engineering correction to the runner inherited at `ad50383f`. The pinned Python wrapper uses `(offsets.numel() - 1) // self.num_tables` at [line 851](source/vendor/FBTT-Embedding/tt_embeddings_ops.py#L851). Its [single-table class](source/vendor/FBTT-Embedding/tt_embeddings_ops.py#L889) returns the first table. [CUDA preprocessing](source/vendor/FBTT-Embedding/tt_embeddings_cuda.cu#L1346) reads adjacent offset pairs. The previous runner supplied N offsets for N one-ID bags, leaving the final ID outside the covered intervals. The Python adapter now supplies [0, …, N], checks row count and width, and rejects empty or non-vector input. New dense tables, readout and role coordinates now move with the TT modules at construction, including reload.

The loader now checks hashes of views, bootstrap and freeze helpers, in addition to the trainer, selection, protocol, upstream code and runtime. Vendor-tree hashing omits generated Python bytecode caches in both directions. Tests use the actual upstream Python forward with substitute CPU kernels, plus singleton, duplicate, final-index, malformed-output, device-placement and freeze-tampering cases. The pinned vendor tree has no edits. [Verification](VERIFICATION.json) preserves the earlier preparation record and adds a source manifest.

## D · Interpretation

The CPU adapter contract passes. Scientific status stays **UNTESTED**. No archive download, trained model, quality, payload, throughput, new GPU job or fresh observations occurred in AM-01.

## C · Counter-hypothesis

A stub cannot establish CUDA compatibility, TT gradients, optimizer behavior, data transfer cost or GPU speed. The old setup and build assumptions still require a real compiler and GPU check.

## U · Remaining requirements

The ML-1M archive has appeared in other pilots including [MA-1074](https://github.com/Unjuno/functional-quotient-compression/commit/1e2ee9cadd2245e32f1a2003c4ef99e7fcdfc433). This does not establish which MA-1066 pairs were exposed. Conservatively retire that archive for confirmation. The freeze and audit paths reject it before downloading or creating a marker. Keep the original protocol as historical context. A separate prospective amendment must specify a new holdout, dimensions, mapping, source checks, development choices and a reviewed GPU profile before confirmatory work. The registered optimized TT control remains mandatory.
