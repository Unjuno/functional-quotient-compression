# MA-1073 · AM-01

**H.** Two field-specific views of one QR codebook should restore useful distinctions at low marginal cost.

**T.** [Development](runs/development.json) completed for all 148 panel × seed × method cases. E and F have 246,842 and 172,173 training events and 53,127 and 34,454 development events. Per-method epochs minimize mean development logloss. The highest development AUC among rotations selects alias.matched.rotate for five epochs (mean AUC .642148, BCE .656442). All methods will be reported.

**D.** SCREENING. The audit is still sealed. No changes to the [protocol](PROTOCOL.json).

**C.** A simple pairwise bilinear interaction can absorb the field rotations.

**U.** Freeze, fresh run, independent replay and deployment cost measurement pending.
