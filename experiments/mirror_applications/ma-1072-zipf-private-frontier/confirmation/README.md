# MA-1072 · AM-03 · Independent follow-up on unknown-user handling

AM-02 motivated the hypothesis that a substantial part of the logloss gap arises from unknown-user hash outputs. This is a separate prospective check. The original decision stays fixed. No C/D ratings were inspected at registration.

**H.** The train-membership fallback reduces future BCE by .015 and improves AUC by .01 at small incremental state on each untouched time and user partition. Personalization must additionally help against an all-mean user and is compared with a smoothed item prior.

**T.** Reuse the [frozen DHE, GMF and private state](../FRESH_FREEZE.json) training settings without local tuning. Compare two equivalent membership codecs, static mean, zero and frequency-weighted alternatives, full, TT8, item prior and same-ID bias, gain and rotation. See [AM-03 protocol](PROTOCOL.json).

**D.** SCREENING. Scope is a known/unknown bit. No advantage specific to a rotation is assumed.

**C.** Unknown users may be better served by an ordinary smoothed item-rate predictor. Aggregate logloss could improve simply by avoiding individual user conditioning.

**U.** Two further MovieLens cohorts leave other services, hardware, production queries and capacity open.
