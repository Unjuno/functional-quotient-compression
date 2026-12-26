# MA-1071 · FAIL

**H · Hypothesis.** A task and a regional factor on expert gate logits can reduce pair-specific storage while improving held-cell loss and preserving per-cell AUC.

**T · Facts.** UCI restaurant interactions, 695 train, 174 development, 292 audit. Six observed and three deliberately hidden cells. Five fresh seeds 107110–107114, five common epochs, nine methods. [All 45 models](VERIFICATION.json) matched after retraining. Nine tests pass.

**D · Interpretation.** FAIL. Hidden-cell mean loss is .649798 vs .650865 native, .669537 six pair-specific gates and .646514 uniform. Mirror saves 15.72% vs six trained pair gates and adds 95 B to native. The primary loss gate misses in every seed.

**C · Alternative.** Ordinary sharing may be preferable with few events in two regions. The task part can be absorbed into the already private affine gates.

**U · Open.** The result concerns one interaction-disjoint panel. Held cells combine facet and geography. New regions, online ranking, large datasets and capacity remain open. See the [full report](RESULTS.md).
