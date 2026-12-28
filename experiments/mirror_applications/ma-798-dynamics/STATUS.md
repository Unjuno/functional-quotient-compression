# MA-798 · FAIL

H (hypothesis) — Rotating each atom by a state-dependent phase improves unseen signed combinations over fixed low-rank and nonlinear recurrent controls without unstable rollouts.

T (fact) — Freeze 721c9935. Seeds 79801–03. Per world 16 seen and 8 held tasks with 256 trajectories per split. Adam 250 steps. Three unit tests and 18 reload checks.

D (fact) — All payloads 2146 B, 512 matrix MACs per step. Means of three worlds. Amplification is the mean of per-world maximum final perturbation ratios.

|Method|Relative RMS|Drop one|Amplification|CPU µs/step|
|---|---:|---:|---:|---:|
|Static|.09370|.13267|.00191|.277|
|Modular tanh|.09331|.13254|.00184|.333|
|Sigmoid|.09429|.13289|.00184|.394|
|Input rotation|.15288|.15797|.00167|.466|
|Readout rotation|.15359|.15829|.00172|.695|
|Recurrent Mirror|.09534|.13328|.00187|.467|

Zero codes gave .16313 across methods.

D (interpretation) — FAIL. The recurrent insertion beats input and readout and depends on both active components. Static low rank is faster and slightly more accurate at equal bytes.

C (counter-hypothesis) — The teacher favors tanh. Low state amplitudes may also make linear updates adequate.

U — Supplied codes, synthetic stable sequences, finite float32 perturbations, no proof of stability, task discovery or capacity gain.
