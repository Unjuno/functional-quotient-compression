# MA-1073 status

Status: **SCREENING — development pilot only**. Audit was not opened.

H: Shared categorical code with field-specific Mirror views can preserve field functions at lower bytes than independent tables/QR and beat the same shared decoder without Mirror or a simple gate.

T: MovieLens 1M explicit-rating GMF; official archive hash checked; previous MA-1063/1064 audit user-item pairs excluded; chronological 70/15/15, but DEV-01 used deterministic every-10th-row train/dev subsamples only. One CPU seed (107300), one epoch. Methods: independent embeddings, QR-style two partitions, shared low-dimensional field codes + decoder, same plus diagonal field gate, same plus 8-angle field Mirror. Genre is multi-hot mean pooled.

Facts (development pilot):
- AUC/logloss: independent 0.50983/0.69169; QR 0.51127/0.69172; shared 0.52868/0.68724; gate 0.52889/0.68713; Mirror 0.52872/0.68720.
- Serialized state + method metadata payload bytes: independent 713,090; QR 715,236; shared 364,145; gate 368,261; Mirror 365,916.
- Single epoch wall seconds: independent 2.16; QR 0.29; shared 0.48; gate 0.49; Mirror 0.69. Timings are uncalibrated and no inference latency was measured.

D: NOT ESTABLISHED. Shared code achieves about half serialized state size in this pilot, but the Mirror variant does not beat the shared baseline or gate, and no convergence/fresh/full-byte frontier exists.

C: The apparent gain is shared parameterization / short-budget learning efficiency; a simple gate matches or slightly exceeds Mirror. QR implementation/setup is not a canonical published TT-Rec baseline.

U: Full development seeds/epochs; exact per-field ablation delta; comparison at matched serialized bytes; independently verified serializer/round-trip; inference latency; fresh seeds; formal QR implementation. No capacity or broad recommender claim follows from the pilot.
