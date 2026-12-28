# MA-995

H (hypothesis) Combining rank-32 interpolation with int8 coding remains nondominated and preserves float accuracy at fewer bytes than float and dense int8.

T (fact) SONICOM P0001–30 train, P0031–36 development, P0061–66 held. 32 measured directions and 761 held per listener.

|method|private bytes|100 listeners bytes|LSD dB|degrees|CPU us|
|---|---:|---:|---:|---:|---:|
|mean|32|678964|4.865|17.94|4|
|four|36|19996844|4.686|13.49|1222|
|grid|26912|2700844|4.485|23.89|3792|
|dense|26912|3366964|3.122|4.06|5117|
|rank 16|2080|897204|3.259|4.33|4271|
|rank 32|4128|1115444|3.056|3.94|4382|
|dense int8|6756|1351364|3.191|4.09|3826|
|rank 16 int8|548|744004|3.273|4.30|3607|
|rank 32 int8|1060|808644|3.088|3.97|3581|

D (interpretation) PROMISING. Nondominated means are mean, four, rank 32 and both quantized ranks. Rank 32 int8 improves average LSD and saves 40.2% versus dense int8 at 100 listeners. Its .031 dB average quantization penalty reaches .097 dB on P0066. The shared 702644 bytes count once. At one listener dense int8 costs 682520 bytes vs 703704 for rank 32 int8. Savings start at five listeners.

C (hypothesis) Quantization hurts dense interpolation more (.069 vs .031 dB), consistent with smoothing by PCA. Standard low-rank coding implements the entire combination. Timing order can change on repeated runs.

U (unknown) Human localization, phase and streaming, and matching anthropometric data. MA-992 uses different listeners and cannot supply a paired baseline.
