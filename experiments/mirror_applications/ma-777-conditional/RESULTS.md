# MA-777 · FAIL

H (hypothesis) — A centered shared invertible chart improves withheld condition-behavior pair transfer over conditional linear steering.

T (fact) — Freeze 8e1964ed. Seeds 77701–03, 16 operand pairs per seed and four templates. Three tests and 18 reload checks. Development routing correction documented in FREEZE.md.

D (fact) — Mean held results.

|Method|Adapter B|Error|Positive lift|False trigger|Off-target|µs|
|---|---:|---:|---:|---:|---:|---:|
|Always mean|24704|.6231|1|1|21.521|4.80|
|Gated mean|24704|.6778|.885|.0382|.825|1.77|
|Additive|24704|.6376|.885|.0382|.842|1.79|
|Raw chart|57472|.6376|.885|.0382|.842|4.45|
|Independent|155776|.6767|.740|.0382|.882|5.46|
|Mirror|57472|.6478|.656|.0382|.850|3.96|

Trigger recall .8854. Posthoc replay with matching hashes found raw saturation 100% and centered saturation 5.47–11.33% at absolute tanh above .999.

D (interpretation) — FAIL. Centering addresses saturation but the gated additive baseline beats Mirror on error and positive lift. Shared chart beats independent on transfer error with lower storage.

C (counter-hypothesis) — Nonlinear fitting on observed combinations can distort extrapolation to missing translations.

U — Single LM, synthetic directives and final activations. Positive lift does not establish correct generation.

## Joint redesign

MA-776 and MA-777 both miss simple linear baselines. Saturation is insufficient to explain both. Pause chart-only refinements. A distinct follow-up would first measure non-additive residual variation on training templates, then test an explicit condition interaction against equal-byte linear residuals on new template families.
