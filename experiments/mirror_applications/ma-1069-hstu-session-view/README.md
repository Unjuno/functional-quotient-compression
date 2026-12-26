# MA-1069 — HSTU session-context Mirror view

**Hypothesis:** a compact session-context coordinate on HSTU's shared interaction-model readout can express multiple useful objective-specific user functions with fewer bytes than duplicated user heads/history, while preserving retrieval quality and latency.

**Mirror insertion:** this experiment adds `m` at the HSTU session-conditioned readout so that one physical interaction model can expose distinct logical multiobjective user functions without duplicating user heads or history.

Prior art: PA342. Official source inspected: `facebookresearch/generative-recommenders` commit `8f2707d403571aec909c347ebe8abce4f596eb98`. No model/data run. Official main derives `world_size` directly from `torch.cuda.device_count()` and spawns that many workers; this environment has no CUDA. The official ML-1M config is an HSTU-large 101-epoch run with sequence length 200 and 128 negatives; CPU-only substitutions would not test registered state/P99 serving claims.
