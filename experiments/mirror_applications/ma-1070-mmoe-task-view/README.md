# MA-1070 — MMoE shared expert + task-specific Mirror coordinate

**Hypothesis:** a compact task `m` on nonlinear weights in a native MMoE shared expert pool adds useful task-specific expert functions beyond ordinary per-task MMoE gates, at a better quality/bytes/compute frontier than rank-one fast weights or independent experts.

**Mirror insertion:** this experiment adds `m` to the native shared MMoE expert nonlinear weights so that multiple objectives can use distinct logical experts without duplicating the expert pool.

Prior art: PA343. Feasibility only: the MMoE publication page links no executable implementation or multi-task benchmark data. Current verified public `CriteoClickLogs` is 1 TB and contains only one click label; it cannot test objective conflict. No training or data experiment was run.
