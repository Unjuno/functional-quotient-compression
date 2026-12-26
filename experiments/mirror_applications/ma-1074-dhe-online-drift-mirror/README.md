# MA-1074 — Online DHE drift adaptation

**H:** Updating a small time-window Mirror state on a frozen categorical DHE substrate can recover recommendation quality under temporal drift with fewer online updates and less writable state than updating/rebuilding a full embedding table.

**T (planned):** MovieLens 1M chronological windows; DHE frozen baseline; online controls are no update, trainable DHE decoder/head, sparse item residual update, and item Mirror code update. All update examples are from past windows only. Report AUC/logloss by window, drift lag, writable bytes, update FLOPs and wall time.

**D:** SCREENING; protocol design underway.

**C:** Ordinary sparse residual or head/decoder fine-tuning may match Mirror; MovieLens temporal shifts may be weak and not represent production concept drift.

**U:** Whether an actual window shift is present and whether the online Mirror state adapts without lookahead.
