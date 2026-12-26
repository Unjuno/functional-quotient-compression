# MA-1072 · AM-03

**H · Hypothesis.** An explicit known/unknown user address improves the fixed decoder by ≥.015 BCE and ≥.01 AUC on each new fit, at ≤10% extra bytes, ≥70% QPS and exact preservation of known logits.

**T · Facts.** Independent time and user partitions C/D of MovieLens 32M. Three fresh seeds in each, 15 configurations. All 90 saved models matched after retraining. [Results](RESULTS.md) · [Verification](VERIFICATION.json).

**D · Interpretation.** PROMISING only for the simple packed mean fallback vs raw DHE and the all-mean baseline. FAIL vs the joint full and item-prior criterion. FAIL for matched item rotation. No change to the primary MA-1072 FAIL.

**C · Alternative.** Avoiding unsupported user conditioning is sufficient to generate the improvement. An item prior has lower mean loss on both cohorts.

**U · Open.** Membership cost depends on ID range and cohort definition. Two periods from one service, short fixed budgets and CPU eager timing cannot establish deployment or capacity.
