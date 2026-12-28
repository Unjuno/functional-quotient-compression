# MA-677 · FAIL

H (hypothesis) — A signed hard route restores private correction quality lost to folded atoms.

T (fact) — Freeze 42043fe8. Seeds 67701–03, 12 tasks and 96 train plus 128 test examples per task. Adam 500 steps. Three tests and 54 reload checks.

D (fact) — Relative RMS errors by private rank. Timing and bytes at rank two.

|Method|1|2|4|Bytes|µs/input|
|---|---:|---:|---:|---:|---:|
|Rectifier + private|.211|.201|.213|3843|.089|
|Fold + private|.365|.317|.238|3843|.138|
|Sigmoid|.347|.315|.248|4419|.150|
|Random|.423|.424|.390|3843|.120|
|Mirror|.429|.411|.399|3843|.185|

Rank-two hard route activates 43.8%. Without private weights fold and rectifier errors are .468 and .271 at 1539 B. Independent rank-eight linear updates gave .732 at 9219 B.

D (interpretation) — FAIL. At rank two unconditional private weights perform better and faster. Even the plain rectifier beats rank-four Mirror.

C (counter-hypothesis) — One gate cannot restore all eight signs. GELU teachers favor rectification. The result could reflect fit bias rather than unavoidable compression loss.

U — Fixed updates only. No native LoRAHub, natural tasks or conditional kernel speedup.

## Family redesign after MA-676 and MA-677

Fact — The shifted rectifier beats folds at equal bytes in both screens. MA-677 reproduces the gap without pruning.

Interpretation — Pause absolute-value folds as a standalone mechanism. Pruning alone cannot explain the common deficit.

Hypothesis — Retain a signed bypass per atom. Half the sum of the folded and signed responses is exactly ReLU, so the equal-byte native rectifier already tests this fixed bypass. A future distinct test must compare a learned asymmetric branch to a matched parametric rectifier and preserve signed task information before selection. No further claim for the fixed bypass.
