# Mirror Application Status Board

Updated: 2026-12-30 UTC
Canonical branch: `research/mirror-application-worker-ready-20261007`

## Program totals (reconciled from authoritative 1155-row registry)

- Registered candidates: **1155**
- Claim ledger entries: **1108**, including non-result dispositions.
- P0: **630** (496 FAIL, 33 NOT ESTABLISHED, 61 PROMISING, 40 UNTESTED)
- P1: **422** (158 FAIL, 45 NOT ESTABLISHED, 212 PROMISING, 7 UNTESTED)
- P2: **103** (32 FAIL, 15 NOT ESTABLISHED, 56 PROMISING)
- Current MA statuses: **686 FAIL, 93 NOT ESTABLISHED, 329 PROMISING, 47 UNTESTED**
- 47 baseline experiment directories remain present; verified external outcomes are linked to their dedicated branches in the registry and claim ledger.
- New research: MA-876..935 (60 candidates), PA236..PA265 (30 primary sources). See the current Next candidate section for the live queue.
- Twelfth literature sweep added MA-936..995 (60 UNTESTED; 47 P0/13 P1) and PA266..PA295. No new experiment results were claimed. see the current Next candidate section.
- Thirteenth literature sweep added MA-996..1045 (50 UNTESTED; 40 P0/10 P1) and PA296..PA325. IDs MA-1000+ use four digits; consult `check_registry_integrity.py`. No new experiment results.
- Fourteenth sweep added **MA-1046..1095** (50 UNTESTED; 40 P0 / 10 P1) and **PA326..PA350**. Focus: time-series foundation forecasting, recommender embedding tables, and Earth-observation multi-sensor networks. No new experiment results; see the current Next candidate section.
- Fifteenth direct-prior sweep added **MA-1096..1115** (20 UNTESTED, 16 P0 / 4 P1) and **PA351..371**. A gauge-invariant LoRA audit harness is present; its unit tests are **not** trained-model evidence. see the current Next candidate section.
- Research support PA372..381 and a **separate 48-row / two-seed real-digit shifted-task code pilot** have been added. Structured 8-value Mirror m improved average CE versus 6-value diagonal code but FAILED the preregistered full quality/bytes/runtime gate. This is an **exploratory negative pilot**, not an MA-1096/1099/1115 completed experiment. The pilot remains exploratory and does not change registry statuses. See [function-space review](../../docs/phase2/MIRROR_FUNCTION_SPACE_FALSIFICATION_2026-10-08.md) and [pilot results](research_intake/natural_digit_function_20261008/RESULTS.md).
- Sixteenth literature sweep added **MA-1116..1155** (40 UNTESTED; 33 P0 / 7 P1) and **PA382..413** (32 primary sources): knowledge graph relation operators, camera ISP/lens optics, robot dynamics and room neural acoustic fields. No new MA measurements. See [sixteenth research notes](../../docs/phase2/MIRROR_APPLICATION_RESEARCH_NOTES_2026-10-08_SIXTEENTH_SWEEP.md) and [40 per-ID test blueprints](../../docs/phase2/MIRROR_APPLICATION_EXPERIMENT_BLUEPRINTS_MA1116_1155.md); see the current Next candidate section.
- PROMISING is **not** ADOPTED. Treat reports with strict-gate misses or exploratory protocol deviations at their documented scope.
- SRM/TM and prior Phase I results are not MA statuses.

## Next candidate

C47 encode assignment in vocabulary order. [C46](c46-inverse-norm/STATUS.md) FAIL low norm. Both norm directions miss frequency ranks. Redesign as exact coding. [C45](c45-implicit-mask/STATUS.md) FAIL high norm. [C44](c44-allocation-controls/STATUS.md) FAIL on frequency contrast. [C43](c43-weighted-precision/STATUS.md) PROMISING on 2 of 3 seeds. [C42](c42-mixed-bits/STATUS.md) FAIL versus uniform and random precision. [C41](c41-sparse-private/STATUS.md) FAIL. One extra private row did not help even with the pool intact. Stop concentrating rows on a single book. [C40](c40-outlier-row/STATUS.md) FAIL. Forced singleton hurts four books. [C39](c39-matched-rows/STATUS.md) FAIL on replication, strong Shakespeare concentration. [C38](c38-six-books/STATUS.md) FAIL on coverage and margin. [C37](c37-confidence-gate/STATUS.md) FAIL on matched calibration. [C36](c36-fixed-mixture/STATUS.md) FAIL at fixed settings. [C35](c35-confidence/STATUS.md) FAIL across both corpora. Strong effect in uncertain A windows only. [C34](c34-alternate-books/STATUS.md) FAIL on alternate corpus. [C33](c33-soft-bigram/STATUS.md) PROMISING across all six seeds. [C32](c32-soft-address/STATUS.md) FAIL for soft unigram versus hard bigram. [C31](c31-bigram-routing/STATUS.md) FAIL on quality despite better identification. [C30](c30-crossed-addresses/STATUS.md) FAIL on independent gain contribution. [C29](c29-oracle-codes/STATUS.md) FAIL. Oracle hidden routing alone recovered only 0.00083 NLL. [C28](c28-independent-books/STATUS.md) FAIL on independent books. [C27](c27-gain-confirmation/STATUS.md) PROMISING on 4 of 6 seeds. [C26](c26-fixed-targets/STATUS.md) FAIL for both arms together despite six gain improvements. [C25](c25-paired-replication/STATUS.md) FAIL on seed replication. [C24](c24-batched-codes/STATUS.md) FAIL on quality despite faster equivalent execution. [C23](c23-combined-history/STATUS.md) PROMISING versus both components with a latency penalty. [C22](c22-history-control/STATUS.md) FAIL versus matched history. [C21](c21-prefix-routing/STATUS.md) PROMISING with 256-byte history, slower dispatch. [C20](c20-inference-ablation/STATUS.md) PROMISING on matched backbone ablations. [C19](c19-code-precision/STATUS.md) FAIL on joint replication gate. [C18](c18-domain-vectors/STATUS.md) FAIL against matched input vectors. [C17](c17-three-domains/STATUS.md) PROMISING across three books. [C16](c16-gain-specificity/STATUS.md) FAIL versus shifts. [C15](c15-joint-codes/STATUS.md) FAIL for rotation. Pair gains lead across three seeds. [C14](c14-domain-codes/STATUS.md) FAIL. Swaps hurt but joint training dominates. [C13](c13-plane-budget/STATUS.md) FAIL. Separate angles help versus shared angles but pair gains match them. [C12](c12-distributed-rotation/STATUS.md) FAIL. Extending coverage alone did not rescue frozen coordinates. [C11](c11-frozen-coordinates/STATUS.md) FAIL on frozen calibration. [C10](c10-crossed-seeds/STATUS.md) FAIL. Joint optimization confounds coordinate effects. [C09](c09-dense-sharing/STATUS.md) FAIL against equal-byte gains. [C08](c08-token-budgets/STATUS.md) FAIL at 600 updates. [C07](c07-routing-ablation/STATUS.md) FAIL on independent text. [Combination map](combination_map/index.html). [C06](c06-quantized-routing/STATUS.md) PROMISING for quantized gains but rank one improves mean NLL further. [C05](c05-routed-depth/STATUS.md) FAIL on quality and infeasible storage threshold. Preflight bytes before freezing. [C04](c04-shrinkage/STATUS.md) FAIL. Stop fitting per-task matrix deviations on short histories. Revisit with support-conditioned output prediction and temporal drift controls. [C03](c03-private-frontier/STATUS.md) FAIL on adding rank one. See [47 pending baseline checks](PENDING_AUDIT.csv).

[C01](c01-depth-private/STATUS.md) FAIL. Combining MA-014 and MA-029 principles in a one-expert LM did not beat rotation alone. Combination studies are tracked separately from registry IDs.
[C02](c02-int8-fold/STATUS.md) FAIL. Folding removed rotation overhead at the cost of full resident matrices. INT8 tying dominated the folded variant on mean quality, bytes and CPU latency.

## Verified handoffs

### MA-1078 · NOT ESTABLISHED · 2026-12-29

MA-1078 NOT ESTABLISHED Recommendation frontier intervention screen.

MovieLens CPU subset only. [Report](ma-1078-frontier/RESULTS.md) · [Verification](ma-1078-frontier/VERIFICATION.json)

### MA-1069 · FAIL · 2026-12-29

MA-1069 FAIL Session objective switch intervention screen.

MovieLens session only. [Report](ma-1069-session/RESULTS.md) · [Verification](ma-1069-session/VERIFICATION.json)

### MA-1068 · FAIL · 2026-12-29

MA-1068 FAIL Cold catalog transfer intervention screen.

MovieLens catalog only. [Report](ma-1068-catalog/RESULTS.md) · [Verification](ma-1068-catalog/VERIFICATION.json)

### MA-1061 · NOT ESTABLISHED · 2026-12-29

MA-1061 NOT ESTABLISHED Forecast horizon frontier intervention screen.

ETT CPU subset only. [Report](ma-1061-forecast/RESULTS.md) · [Verification](ma-1061-forecast/VERIFICATION.json)

### MA-967 · PROMISING · 2026-12-29

MA-967 PROMISING Spike budget control intervention screen.

Rate-coded digits only. [Report](ma-967-spikes/RESULTS.md) · [Verification](ma-967-spikes/VERIFICATION.json)

### MA-949 · FAIL · 2026-12-29

MA-949 FAIL Random access video intervention screen.

Video seek only. [Report](ma-949-seek/RESULTS.md) · [Verification](ma-949-seek/VERIFICATION.json)

### MA-947 · FAIL · 2026-12-29

MA-947 FAIL Group decoder compression intervention screen.

Video decoder only. [Report](ma-947-group/RESULTS.md) · [Verification](ma-947-group/VERIFICATION.json)

### MA-940 · FAIL · 2026-12-29

MA-940 FAIL Continuous time decoder intervention screen.

Video interpolation only. [Report](ma-940-time/RESULTS.md) · [Verification](ma-940-time/VERIFICATION.json)

### MA-935 · PROMISING · 2026-12-29

MA-935 PROMISING Factored route programs intervention screen.

Character program only. [Report](ma-935-routes/RESULTS.md) · [Verification](ma-935-routes/VERIFICATION.json)

### MA-934 · FAIL · 2026-12-29

MA-934 FAIL Shared MLP with paired bridges intervention screen.

Character MLP only. [Report](ma-934-pool/RESULTS.md) · [Verification](ma-934-pool/VERIFICATION.json)

### MA-923 · FAIL · 2026-12-29

MA-923 FAIL Adaptive flow solver intervention screen.

Digit flow only. [Report](ma-923-solver/RESULTS.md) · [Verification](ma-923-solver/VERIFICATION.json)

### MA-915 · FAIL · 2026-12-29

MA-915 FAIL Speaker conditioned acoustic RVQ intervention screen.

FSDD acoustic feature only. [Report](ma-915-rvq/RESULTS.md) · [Verification](ma-915-rvq/VERIFICATION.json)

### MA-904 · FAIL · 2026-12-29

MA-904 FAIL Equivariant action response intervention screen.

MuJoCo impulse only. [Report](ma-904-dynamics/RESULTS.md) · [Verification](ma-904-dynamics/VERIFICATION.json)

### MA-901 · PROMISING · 2026-12-29

MA-901 PROMISING Camera and illumination intervention screen.

Synthetic lighting only. [Report](ma-901-light/RESULTS.md) · [Verification](ma-901-light/VERIFICATION.json)

### MA-890 · NOT ESTABLISHED · 2026-12-29

MA-890 NOT ESTABLISHED Public character KV suite intervention screen.

Public text CPU only. [Report](ma-890-suite/RESULTS.md) · [Verification](ma-890-suite/VERIFICATION.json)

### MA-888 · NOT ESTABLISHED · 2026-12-29

MA-888 NOT ESTABLISHED Switching break even intervention screen.

Synthetic CPU runtime only. [Report](ma-888-runtime/RESULTS.md) · [Verification](ma-888-runtime/VERIFICATION.json)

### MA-885 · PROMISING · 2026-12-29

MA-885 PROMISING Cross-tokenizer handoff intervention screen.

Synthetic span only. [Report](ma-885-tokens/RESULTS.md) · [Verification](ma-885-tokens/VERIFICATION.json)

### MA-884 · PROMISING · 2026-12-29

MA-884 PROMISING Target trajectory correction intervention screen.

Synthetic correction only. [Report](ma-884-correct/RESULTS.md) · [Verification](ma-884-correct/VERIFICATION.json)

### MA-875 · PROMISING · 2026-12-29

MA-875 PROMISING Gain vs writable matrix intervention screen.

Synthetic gain only. [Report](ma-875-gain/RESULTS.md) · [Verification](ma-875-gain/VERIFICATION.json)

### MA-870 · PROMISING · 2026-12-29

MA-870 PROMISING Private protocol exceptions intervention screen.

Synthetic policy only. [Report](ma-870-policy/RESULTS.md) · [Verification](ma-870-policy/VERIFICATION.json)

### MA-868 · PROMISING · 2026-12-29

MA-868 PROMISING Dynamic coalition topology intervention screen.

Synthetic mesh only. [Report](ma-868-mesh/RESULTS.md) · [Verification](ma-868-mesh/VERIFICATION.json)

### MA-863 · FAIL · 2026-12-29

MA-863 FAIL Task switching on a path intervention screen.

Synthetic switch only. [Report](ma-863-switch/RESULTS.md) · [Verification](ma-863-switch/VERIFICATION.json)

### MA-861 · FAIL · 2026-12-29

MA-861 FAIL Quantized chart coordinates intervention screen.

Synthetic codec only. [Report](ma-861-codec/RESULTS.md) · [Verification](ma-861-codec/VERIFICATION.json)

### MA-859 · FAIL · 2026-12-29

MA-859 FAIL Bezier surface ensemble intervention screen.

Synthetic surface only. [Report](ma-859-surface/RESULTS.md) · [Verification](ma-859-surface/VERIFICATION.json)

### MA-854 · PROMISING · 2026-12-29

MA-854 PROMISING Session state replay intervention screen.

Synthetic replay only. [Report](ma-854-replay/RESULTS.md) · [Verification](ma-854-replay/VERIFICATION.json)

### MA-850 · PROMISING · 2026-12-29

MA-850 PROMISING Plastic logical experts intervention screen.

Synthetic expert only. [Report](ma-850-experts/RESULTS.md) · [Verification](ma-850-experts/VERIFICATION.json)

### MA-849 · FAIL · 2026-12-29

MA-849 FAIL Context dependent plasticity intervention screen.

Synthetic plastic only. [Report](ma-849-plastic/RESULTS.md) · [Verification](ma-849-plastic/VERIFICATION.json)

### MA-839 · PROMISING · 2026-12-29

MA-839 PROMISING Layer task tangent compression intervention screen.

Synthetic tangent only. [Report](ma-839-tangent/RESULTS.md) · [Verification](ma-839-tangent/VERIFICATION.json)

### MA-831 · PROMISING · 2026-12-29

MA-831 PROMISING Context generated KAN edge functions intervention screen.

Synthetic edge only. [Report](ma-831-edge/RESULTS.md) · [Verification](ma-831-edge/VERIFICATION.json)

### MA-825 · FAIL · 2026-12-29

MA-825 FAIL Context generated graph programs intervention screen.

Synthetic graph only. [Report](ma-825-program/RESULTS.md) · [Verification](ma-825-program/VERIFICATION.json)

### MA-820 · PROMISING · 2026-12-29

MA-820 PROMISING System regime equilibrium forecasts intervention screen.

Synthetic forecast only. [Report](ma-820-forecast/RESULTS.md) · [Verification](ma-820-forecast/VERIFICATION.json)

### MA-815 · PROMISING · 2026-12-29

MA-815 PROMISING Motor skill cost frontier intervention screen.

Synthetic policy only. [Report](ma-815-policy/RESULTS.md) · [Verification](ma-815-policy/VERIFICATION.json)

### MA-814 · PROMISING · 2026-12-29

MA-814 PROMISING Online motor code adaptation intervention screen.

Synthetic policy only. [Report](ma-814-policy/RESULTS.md) · [Verification](ma-814-policy/VERIFICATION.json)

### MA-812 · PROMISING · 2026-12-29

MA-812 PROMISING Ordered motor option composition intervention screen.

Synthetic policy only. [Report](ma-812-policy/RESULTS.md) · [Verification](ma-812-policy/VERIFICATION.json)

### MA-808 · PROMISING · 2026-12-29

MA-808 PROMISING Observation-conditioned actions intervention screen.

Synthetic policy only. [Report](ma-808-policy/RESULTS.md) · [Verification](ma-808-policy/VERIFICATION.json)

### MA-799 · FAIL · 2026-12-29

MA-799 FAIL Perturbation-guided recurrent coordinates intervention screen.

Synthetic recurrent intervention only. [Report](ma-799-latent/RESULTS.md) · [Verification](ma-799-latent/VERIFICATION.json)

### MA-793 · PROMISING · 2026-12-29

MA-793 PROMISING Routing-free dynamic expert views intervention screen.

Synthetic expert routing only. [Report](ma-793-moe/RESULTS.md) · [Verification](ma-793-moe/VERIFICATION.json)

### MA-782 · PROMISING · 2026-12-29

MA-782 PROMISING Layer by expert router compression intervention screen.

Synthetic expert routing only. [Report](ma-782-moe/RESULTS.md) · [Verification](ma-782-moe/VERIFICATION.json)

### MA-779 · PROMISING · 2026-12-29

MA-779 PROMISING Reversible task switching intervention screen.

Synthetic channel mixing only. [Report](ma-779-flow/RESULTS.md) · [Verification](ma-779-flow/VERIFICATION.json)

### MA-778 · PROMISING · 2026-12-29

MA-778 PROMISING Sparse private steering residual intervention screen.

Synthetic channel mixing only. [Report](ma-778-flow/RESULTS.md) · [Verification](ma-778-flow/VERIFICATION.json)

### MA-774 · PROMISING · 2026-12-29

MA-774 PROMISING Channel mixing gauge audit intervention screen.

Synthetic channel mixing only. [Report](ma-774-flow/RESULTS.md) · [Verification](ma-774-flow/VERIFICATION.json)

### MA-769 · PROMISING · 2026-12-29

MA-769 PROMISING Bayesian NCA failure prediction intervention screen.

Synthetic NCA only. [Report](ma-769-nca/RESULTS.md) · [Verification](ma-769-nca/VERIFICATION.json)

### MA-768 · FAIL · 2026-12-29

MA-768 FAIL Superposed NCA goals intervention screen.

Synthetic NCA only. [Report](ma-768-nca/RESULTS.md) · [Verification](ma-768-nca/VERIFICATION.json)

### MA-766 · FAIL · 2026-12-29

MA-766 FAIL Damage-regime recovery intervention screen.

Synthetic NCA only. [Report](ma-766-nca/RESULTS.md) · [Verification](ma-766-nca/VERIFICATION.json)

### MA-763 · PROMISING · 2026-12-29

MA-763 PROMISING Task and role NCA modulation intervention screen.

Synthetic NCA only. [Report](ma-763-nca/RESULTS.md) · [Verification](ma-763-nca/VERIFICATION.json)

### MA-759 · PROMISING · 2026-12-29

MA-759 PROMISING Patch routed control experts intervention screen.

Synthetic attention control only. [Report](ma-759-control/RESULTS.md) · [Verification](ma-759-control/VERIFICATION.json)

### MA-754 · PROMISING · 2026-12-29

MA-754 PROMISING Image-prompt role attention intervention screen.

Synthetic attention control only. [Report](ma-754-control/RESULTS.md) · [Verification](ma-754-control/VERIFICATION.json)

### MA-750 · PROMISING · 2026-12-29

MA-750 PROMISING Robust relation addresses intervention screen.

Synthetic graph only. [Report](ma-750-graph/RESULTS.md) · [Verification](ma-750-graph/VERIFICATION.json)

### MA-748 · FAIL · 2026-12-29

MA-748 FAIL Bound relation codes intervention screen.

Synthetic graph only. [Report](ma-748-graph/RESULTS.md) · [Verification](ma-748-graph/VERIFICATION.json)

### MA-747 · PROMISING · 2026-12-29

MA-747 PROMISING Schema transfer coordinates intervention screen.

Synthetic graph only. [Report](ma-747-graph/RESULTS.md) · [Verification](ma-747-graph/VERIFICATION.json)

### MA-745 · PROMISING · 2026-12-29

MA-745 PROMISING Relation conditioned attention intervention screen.

Synthetic graph only. [Report](ma-745-graph/RESULTS.md) · [Verification](ma-745-graph/VERIFICATION.json)

### MA-739 · FAIL · 2026-12-29

MA-739 FAIL Spectral quantization gauges intervention screen.

Synthetic operator only. [Report](ma-739-operator/RESULTS.md) · [Verification](ma-739-operator/VERIFICATION.json)

### MA-737 · PROMISING · 2026-12-29

MA-737 PROMISING Operator interpolation audit intervention screen.

Synthetic operator only. [Report](ma-737-operator/RESULTS.md) · [Verification](ma-737-operator/VERIFICATION.json)

### MA-735 · PROMISING · 2026-12-29

MA-735 PROMISING Sensor-conditioned DeepONet intervention screen.

Synthetic operator only. [Report](ma-735-operator/RESULTS.md) · [Verification](ma-735-operator/VERIFICATION.json)

### MA-730 · FAIL · 2026-12-29

MA-730 FAIL Matched ensemble geometry frontier intervention screen.

Synthetic ensemble only. [Report](ma-730-ensemble/RESULTS.md) · [Verification](ma-730-ensemble/VERIFICATION.json)

### MA-728 · FAIL · 2026-12-29

MA-728 FAIL Predictive mode pruning intervention screen.

Synthetic ensemble only. [Report](ma-728-ensemble/RESULTS.md) · [Verification](ma-728-ensemble/VERIFICATION.json)

### MA-727 · PROMISING · 2026-12-29

MA-727 PROMISING Snapshot trajectory compression intervention screen.

Synthetic ensemble only. [Report](ma-727-ensemble/RESULTS.md) · [Verification](ma-727-ensemble/VERIFICATION.json)

### MA-726 · PROMISING · 2026-12-29

MA-726 PROMISING Packed ensemble boundaries intervention screen.

Synthetic ensemble only. [Report](ma-726-ensemble/RESULTS.md) · [Verification](ma-726-ensemble/VERIFICATION.json)

### MA-723 · PROMISING · 2026-12-29

MA-723 PROMISING Task-conditioned subspace posterior intervention screen.

Synthetic posterior only. [Report](ma-723-posterior/RESULTS.md) · [Verification](ma-723-posterior/VERIFICATION.json)

### MA-720 · PROMISING · 2026-12-29

MA-720 PROMISING Reversible capability merging intervention screen.

Synthetic model merge only. [Report](ma-720-merge/RESULTS.md) · [Verification](ma-720-merge/VERIFICATION.json)

### MA-717 · PROMISING · 2026-12-29

MA-717 PROMISING Model Stock interpolation intervention screen.

Synthetic model merge only. [Report](ma-717-merge/RESULTS.md) · [Verification](ma-717-merge/VERIFICATION.json)

### MA-706 · PROMISING · 2026-12-29

MA-706 PROMISING Query-dependent GSOFT cache reads intervention screen.

Synthetic dynamic attention only. [Report](ma-706-factor/RESULTS.md) · [Verification](ma-706-factor/VERIFICATION.json)

### MA-703 · PROMISING · 2026-12-29

MA-703 PROMISING Projective completion of unseen reflection axes intervention screen.

Synthetic reflection only. [Report](ma-703-factor/RESULTS.md) · [Verification](ma-703-factor/VERIFICATION.json)

### MA-700 · PROMISING · 2026-12-29

MA-700 PROMISING Quantized canonical KV cache intervention screen.

Synthetic KV only. [Report](ma-700-kv/RESULTS.md) · [Verification](ma-700-kv/VERIFICATION.json)

### MA-698 · PROMISING · 2026-12-29

MA-698 PROMISING Known vs learned KV translation intervention screen.

Synthetic KV only. [Report](ma-698-kv/RESULTS.md) · [Verification](ma-698-kv/VERIFICATION.json)

### MA-696 · PROMISING · 2026-12-29

MA-696 PROMISING CLSA shared sparse reads intervention screen.

Synthetic KV only. [Report](ma-696-kv/RESULTS.md) · [Verification](ma-696-kv/VERIFICATION.json)

### MA-687 · PROMISING · 2026-12-29

MA-687 PROMISING Hopfield reservoir for edit codes intervention screen.

Synthetic edit only. [Report](ma-687-edit/RESULTS.md) · [Verification](ma-687-edit/VERIFICATION.json)

### MA-684 · PROMISING · 2026-12-29

MA-684 PROMISING Stream-specific writable memory intervention screen.

Synthetic stream only. [Report](ma-684-stream/RESULTS.md) · [Verification](ma-684-stream/VERIFICATION.json)

### MA-683 · PROMISING · 2026-12-29

MA-683 PROMISING Dynamic stream creation intervention screen.

Synthetic stream only. [Report](ma-683-stream/RESULTS.md) · [Verification](ma-683-stream/VERIFICATION.json)

### MA-682 · PROMISING · 2026-12-29

MA-682 PROMISING Leakage constrained private stream allocation intervention screen.

Synthetic stream only. [Report](ma-682-stream/RESULTS.md) · [Verification](ma-682-stream/VERIFICATION.json)

### MA-678 · PROMISING · 2026-12-29

MA-678 PROMISING MoLE router distillation intervention screen.

Synthetic LoRA only. [Report](ma-678-lora/RESULTS.md) · [Verification](ma-678-lora/VERIFICATION.json)

### MA-675 · FAIL · 2026-12-29

MA-675 FAIL Signed LoRA code arithmetic intervention screen.

Synthetic LoRA only. [Report](ma-675-lora/RESULTS.md) · [Verification](ma-675-lora/VERIFICATION.json)

### MA-668 · PROMISING · 2026-12-29

MA-668 PROMISING Implicit filter quantization gauge View intervention screen.

Synthetic SSM only. [Report](ma-668-ssm/RESULTS.md) · [Verification](ma-668-ssm/VERIFICATION.json)

### MA-667 · PROMISING · 2026-12-29

MA-667 PROMISING Hyena frequency and decay coordinates intervention screen.

Synthetic SSM only. [Report](ma-667-ssm/RESULTS.md) · [Verification](ma-667-ssm/VERIFICATION.json)

### MA-666 · PROMISING · 2026-12-29

MA-666 PROMISING Hyena shared filter atoms intervention screen.

Synthetic SSM only. [Report](ma-666-ssm/RESULTS.md) · [Verification](ma-666-ssm/VERIFICATION.json)

### MA-662 · PROMISING · 2026-12-29

MA-662 PROMISING Mamba domain View of state dynamics intervention screen.

Synthetic SSM only. [Report](ma-662-ssm/RESULTS.md) · [Verification](ma-662-ssm/VERIFICATION.json)

### MA-659 · PROMISING · 2026-12-29

MA-659 PROMISING Surprise-gated Mirror state allocation intervention screen.

Synthetic memory only. [Report](ma-659-memory/RESULTS.md) · [Verification](ma-659-memory/VERIFICATION.json)

### MA-657 · PROMISING · 2026-12-29

MA-657 PROMISING Hopfield reservoir of writable Mirror states intervention screen.

Synthetic memory only. [Report](ma-657-memory/RESULTS.md) · [Verification](ma-657-memory/VERIFICATION.json)

### MA-656 · PROMISING · 2026-12-29

MA-656 PROMISING Product-key Mirror program memory intervention screen.

Synthetic memory only. [Report](ma-656-memory/RESULTS.md) · [Verification](ma-656-memory/VERIFICATION.json)

### MA-654 · PROMISING · 2026-12-29

MA-654 PROMISING Titans persistent memory Mirror bank intervention screen.

Synthetic memory only. [Report](ma-654-memory/RESULTS.md) · [Verification](ma-654-memory/VERIFICATION.json)

### MA-650 · FAIL · 2026-12-29

MA-650 FAIL Optimizer-state superposition with task Mirrors intervention screen.

Synthetic optimizer only. [Report](ma-650-optim/RESULTS.md) · [Verification](ma-650-optim/VERIFICATION.json)

### MA-648 · PROMISING · 2026-12-29

MA-648 PROMISING Learned optimizer with scale code intervention screen.

Synthetic optimizer only. [Report](ma-648-optim/RESULTS.md) · [Verification](ma-648-optim/VERIFICATION.json)

### MA-645 · PROMISING · 2026-12-29

MA-645 PROMISING Task-conditioned gradient subspace intervention screen.

Synthetic optimizer only. [Report](ma-645-optim/RESULTS.md) · [Verification](ma-645-optim/VERIFICATION.json)

### MA-644 · FAIL · 2026-12-29

MA-644 FAIL Factorized layer GaLore Mirror projectors intervention screen.

Synthetic optimizer only. [Report](ma-644-optim/RESULTS.md) · [Verification](ma-644-optim/VERIFICATION.json)

### MA-642 · PROMISING · 2026-12-29

MA-642 PROMISING Online consolidation and retirement intervention screen.

Synthetic consolidation only. [Report](ma-642-edit/RESULTS.md) · [Verification](ma-642-edit/VERIFICATION.json)

### MA-638 · PROMISING · 2026-12-29

MA-638 PROMISING Key-conditioned nonlinear edit addresses intervention screen.

Synthetic GRACE only. [Report](ma-638-edit/RESULTS.md) · [Verification](ma-638-edit/VERIFICATION.json)

### MA-630 · FAIL · 2026-12-29

MA-630 FAIL Function code arithmetic intervention screen.

Synthetic composition only. [Report](ma-630-meta/RESULTS.md) · [Verification](ma-630-meta/VERIFICATION.json)

### MA-629 · FAIL · 2026-12-29

MA-629 FAIL Shared and private modulation storage intervention screen.

Synthetic modulation only. [Report](ma-629-meta/RESULTS.md) · [Verification](ma-629-meta/VERIFICATION.json)

### MA-625 · PROMISING · 2026-12-29

MA-625 PROMISING Probabilistic function coordinates intervention screen.

Synthetic Gaussian tasks only. [Report](ma-625-meta/RESULTS.md) · [Verification](ma-625-meta/VERIFICATION.json)

### MA-620 · FAIL · 2026-12-29

MA-620 FAIL Superposed function codes intervention screen.

Synthetic function lookup only. [Report](ma-620-modules/RESULTS.md) · [Verification](ma-620-modules/VERIFICATION.json)

### MA-619 · PROMISING · 2026-12-29

MA-619 PROMISING Product key routing intervention screen.

Synthetic function lookup only. [Report](ma-619-modules/RESULTS.md) · [Verification](ma-619-modules/VERIFICATION.json)

### MA-615 · PROMISING · 2026-12-29

MA-615 PROMISING Compressed module paths intervention screen.

Synthetic module paths only. [Report](ma-615-modules/RESULTS.md) · [Verification](ma-615-modules/VERIFICATION.json)

### MA-609 · PROMISING · 2026-12-29

MA-609 PROMISING AdapterDrop hierarchy intervention screen.

Synthetic residual adapters only. [Report](ma-609-dynamic/RESULTS.md) · [Verification](ma-609-dynamic/VERIFICATION.json)

### MA-605 · FAIL · 2026-12-29

MA-605 FAIL Input-conditioned low-rank update intervention screen.

Synthetic conditional regression only. [Report](ma-605-dynamic/RESULTS.md) · [Verification](ma-605-dynamic/VERIFICATION.json)

### MA-595 · FAIL · 2026-12-29

MA-595 FAIL Joint task codes for prompts and adapters intervention screen.

Synthetic prefix only. [Report](ma-595-prefix/RESULTS.md) · [Verification](ma-595-prefix/VERIFICATION.json)

### MA-593 · FAIL · 2026-12-29

MA-593 FAIL Holographic prompt pool intervention screen.

Synthetic prefix only. [Report](ma-593-prefix/RESULTS.md) · [Verification](ma-593-prefix/VERIFICATION.json)

### MA-590 · FAIL · 2026-12-29

MA-590 FAIL Structured prefix generation intervention screen.

Synthetic prefix only. [Report](ma-590-prefix/RESULTS.md) · [Verification](ma-590-prefix/VERIFICATION.json)

### MA-588 · FAIL · 2026-12-29

MA-588 FAIL Prune latent reconstruction factors intervention screen.

Synthetic attention KV only. [Report](ma-588-mla/RESULTS.md) · [Verification](ma-588-mla/VERIFICATION.json)

### MA-587 · PROMISING · 2026-12-29

MA-587 PROMISING Task-conditioned MLA reconstruction intervention screen.

Synthetic attention KV only. [Report](ma-587-mla/RESULTS.md) · [Verification](ma-587-mla/VERIFICATION.json)

### MA-584 · FAIL · 2026-12-29

MA-584 FAIL Adaptive latent rank and reconstruction intervention screen.

Synthetic attention KV only. [Report](ma-584-mla/RESULTS.md) · [Verification](ma-584-mla/VERIFICATION.json)

### MA-580 · PROMISING · 2026-12-29

MA-580 PROMISING Shared gauge for quantized experts intervention screen.

Synthetic quantization only. [Report](ma-580-gauge/RESULTS.md) · [Verification](ma-580-gauge/VERIFICATION.json)

### MA-579 · FAIL · 2026-12-29

MA-579 FAIL One-parameter gauge search intervention screen.

Synthetic quantization only. [Report](ma-579-gauge/RESULTS.md) · [Verification](ma-579-gauge/VERIFICATION.json)

### MA-577 · FAIL · 2026-12-29

MA-577 FAIL Bitwidth-specific gauge intervention screen.

Synthetic quantization only. [Report](ma-577-gauge/RESULTS.md) · [Verification](ma-577-gauge/VERIFICATION.json)

### MA-572 · FAIL · 2026-12-29

MA-572 FAIL Addressed equilibrium dynamics intervention screen.

Synthetic equilibrium only. [Report](ma-572-depth/RESULTS.md) · [Verification](ma-572-depth/VERIFICATION.json)

### MA-570 · PROMISING · 2026-12-29

MA-570 PROMISING State-conditioned recurrent Transformer intervention screen.

Synthetic recurrent Transformer only. [Report](ma-570-depth/RESULTS.md) · [Verification](ma-570-depth/VERIFICATION.json)

### MA-568 · PROMISING · 2026-12-29

MA-568 PROMISING Layer-specific routing coordinates intervention screen.

Synthetic routing only. [Report](ma-568-depth/RESULTS.md) · [Verification](ma-568-depth/VERIFICATION.json)

### MA-566 · FAIL · 2026-12-29

MA-566 FAIL Compensating unseen layer omissions intervention screen.

Synthetic LayerDrop only. [Report](ma-566-depth/RESULTS.md) · [Verification](ma-566-depth/VERIFICATION.json)

### MA-564 · FAIL · 2026-12-29

MA-564 FAIL Pruning elastic configuration codes intervention screen.

Synthetic nested FFN only. [Report](ma-564-elastic/RESULTS.md) · [Verification](ma-564-elastic/VERIFICATION.json)

### MA-563 · FAIL · 2026-12-29

MA-563 FAIL Task-conditioned elastic subnetwork intervention screen.

Synthetic nested FFN only. [Report](ma-563-elastic/RESULTS.md) · [Verification](ma-563-elastic/VERIFICATION.json)

### MA-559 · PROMISING · 2026-12-29

MA-559 PROMISING Nested shared and private neuron bands intervention screen.

Synthetic nested FFN only. [Report](ma-559-elastic/RESULTS.md) · [Verification](ma-559-elastic/VERIFICATION.json)

### MA-555 · FAIL · 2026-12-29

MA-555 FAIL Conditional LayerNorm only intervention screen.

Synthetic normalization only. [Report](ma-555-film/RESULTS.md) · [Verification](ma-555-film/VERIFICATION.json)

### MA-552 · PROMISING · 2026-12-29

MA-552 PROMISING FiLM generator with sparse residual codes intervention screen.

Synthetic FiLM only. [Report](ma-552-film/RESULTS.md) · [Verification](ma-552-film/VERIFICATION.json)

### MA-549 · PROMISING · 2026-12-29

MA-549 PROMISING Robust address distance intervention screen.

Synthetic address noise only. [Report](ma-549-fv/RESULTS.md) · [Verification](ma-549-fv/VERIFICATION.json)

### MA-548 · FAIL · 2026-12-29

MA-548 FAIL Compressed intervention placement intervention screen.

Synthetic placement only. [Report](ma-548-fv/RESULTS.md) · [Verification](ma-548-fv/VERIFICATION.json)

### MA-544 · PROMISING · 2026-12-29

MA-544 PROMISING Sparse private residual execution intervention screen.

Synthetic permutation only. [Report](ma-544-fv/RESULTS.md) · [Verification](ma-544-fv/VERIFICATION.json)

### MA-543 · FAIL · 2026-12-29

MA-543 FAIL Dynamic function-vector update as fast state intervention screen.

Synthetic online cue only. [Report](ma-543-fv/RESULTS.md) · [Verification](ma-543-fv/VERIFICATION.json)

### MA-542 · NOT ESTABLISHED · 2026-12-29

MA-542 NOT ESTABLISHED Attention-head function vector compression intervention screen.

Synthetic permutation only. [Report](ma-542-fv/RESULTS.md) · [Verification](ma-542-fv/VERIFICATION.json)

### MA-541 · PROMISING · 2026-12-29

MA-541 PROMISING Depth-specific function-vector composition intervention screen.

Synthetic permutation only. [Report](ma-541-fv/RESULTS.md) · [Verification](ma-541-fv/VERIFICATION.json)

### MA-538 · FAIL · 2026-12-29

MA-538 FAIL Feature-space address memory intervention screen.

Synthetic memory only. [Report](ma-538-sae/RESULTS.md) · [Verification](ma-538-sae/VERIFICATION.json)

### MA-537 · PROMISING · 2026-12-29

MA-537 PROMISING LISTA-like atom routing intervention screen.

Synthetic sparse recovery only. [Report](ma-537-sae/RESULTS.md) · [Verification](ma-537-sae/VERIFICATION.json)

### MA-536 · PROMISING · 2026-12-29

MA-536 PROMISING Shared/private transcoder circuits intervention screen.

Synthetic transcoder only. [Report](ma-536-sae/RESULTS.md) · [Verification](ma-536-sae/VERIFICATION.json)

### MA-535 · FAIL · 2026-12-29

MA-535 FAIL Factorized transcoder feature programs intervention screen.

Synthetic transcoder only. [Report](ma-535-sae/RESULTS.md) · [Verification](ma-535-sae/VERIFICATION.json)

### MA-532 · NOT ESTABLISHED · 2026-12-29

MA-532 NOT ESTABLISHED Quantized sparse coefficients intervention screen.

Synthetic SAE quantization only. [Report](ma-532-sae/RESULTS.md) · [Verification](ma-532-sae/VERIFICATION.json)

### MA-531 · FAIL · 2026-12-29

MA-531 FAIL Validation pruning of SAE steering atoms intervention screen.

Synthetic SAE pruning only. [Report](ma-531-sae/RESULTS.md) · [Verification](ma-531-sae/VERIFICATION.json)

### MA-529 · FAIL · 2026-12-29

MA-529 FAIL Conditional SAE steering intervention screen.

Synthetic SAE steering only. [Report](ma-529-sae/RESULTS.md) · [Verification](ma-529-sae/VERIFICATION.json)

### MA-525 · PROMISING · 2026-12-29

MA-525 PROMISING Robust task vector addresses FV screen.

Synthetic noisy task vectors only. [Report](ma-525-fv/RESULTS.md) · [Verification](ma-525-fv/VERIFICATION.json)

### MA-524 · FAIL · 2026-12-29

MA-524 FAIL Pre-attention vector superposition FV screen.

Synthetic task vector superposition only. [Report](ma-524-fv/RESULTS.md) · [Verification](ma-524-fv/VERIFICATION.json)

### MA-523 · NOT ESTABLISHED · 2026-12-29

MA-523 NOT ESTABLISHED Private correction of function vectors FV screen.

Synthetic nanoGPT function vectors only. [Report](ma-523-fv/RESULTS.md) · [Verification](ma-523-fv/VERIFICATION.json)

### MA-515 · FAIL · 2026-12-29

MA-515 FAIL Quantized task interventions intervention screen.

Synthetic nanoGPT code quantization only. [Report](ma-515-reft/RESULTS.md) · [Verification](ma-515-reft/VERIFICATION.json)

### MA-514 · FAIL · 2026-12-29

MA-514 FAIL Validation pruning of activation atoms intervention screen.

Synthetic nanoGPT pruning only. [Report](ma-514-reft/RESULTS.md) · [Verification](ma-514-reft/VERIFICATION.json)

### MA-513 · FAIL · 2026-12-29

MA-513 FAIL Depth strength schedules intervention screen.

Synthetic nanoGPT schedules only. [Report](ma-513-reft/RESULTS.md) · [Verification](ma-513-reft/VERIFICATION.json)

### MA-512 · PROMISING · 2026-12-29

MA-512 PROMISING Depth-coded steering intervention screen.

Synthetic nanoGPT depth steering only. [Report](ma-512-reft/RESULTS.md) · [Verification](ma-512-reft/VERIFICATION.json)

### MA-509 · FAIL · 2026-12-29

MA-509 FAIL Matched contrast steering intervention screen.

Synthetic nanoGPT steering only. [Report](ma-509-reft/RESULTS.md) · [Verification](ma-509-reft/VERIFICATION.json)

### MA-507 · FAIL · 2026-12-29

MA-507 FAIL Butterfly representation intervention intervention screen.

Synthetic nanoGPT butterfly only. [Report](ma-507-reft/RESULTS.md) · [Verification](ma-507-reft/VERIFICATION.json)

### MA-506 · FAIL · 2026-12-29

MA-506 FAIL Orthogonal nanoGPT interventions intervention screen.

Synthetic nanoGPT retention only. [Report](ma-506-reft/RESULTS.md) · [Verification](ma-506-reft/VERIFICATION.json)

### MA-505 · PROMISING · 2026-12-29

MA-505 PROMISING Sparse private representation corrections intervention screen.

Synthetic sparse interventions only. [Report](ma-505-reft/RESULTS.md) · [Verification](ma-505-reft/VERIFICATION.json)

### MA-500 · PROMISING · 2026-12-29

MA-500 PROMISING Adaptive address redundancy address screen.

Synthetic adaptive redundancy only. [Report](ma-500-address/RESULTS.md) · [Verification](ma-500-address/VERIFICATION.json)

### MA-499 · PROMISING · 2026-12-29

MA-499 PROMISING Hierarchical robust routing address screen.

Synthetic hierarchical routing only. [Report](ma-499-address/RESULTS.md) · [Verification](ma-499-address/VERIFICATION.json)

### MA-497 · PROMISING · 2026-12-29

MA-497 PROMISING Protected packet branch address screen.

Synthetic packet branches only. [Report](ma-497-address/RESULTS.md) · [Verification](ma-497-address/VERIFICATION.json)

### MA-496 · FAIL · 2026-12-29

MA-496 FAIL Robust bound addresses address screen.

Synthetic bound address retrieval only. [Report](ma-496-address/RESULTS.md) · [Verification](ma-496-address/VERIFICATION.json)

### MA-495 · PROMISING · 2026-12-29

MA-495 PROMISING Redundant task addresses address screen.

Synthetic task routing only. [Report](ma-495-address/RESULTS.md) · [Verification](ma-495-address/VERIFICATION.json)

### MA-493 · NOT ESTABLISHED · 2026-12-29

MA-493 NOT ESTABLISHED Online functional codebook growth quantization screen.

Synthetic online codebooks only. [Report](ma-493-codes/RESULTS.md) · [Verification](ma-493-codes/VERIFICATION.json)

### MA-491 · PROMISING · 2026-12-29

MA-491 PROMISING Quantized signed task vectors quantization screen.

Synthetic task vectors only. [Report](ma-491-codes/RESULTS.md) · [Verification](ma-491-codes/VERIFICATION.json)

### MA-490 · PROMISING · 2026-12-29

MA-490 PROMISING Ordered operator dictionary quantization screen.

Synthetic ordered transforms only. [Report](ma-490-codes/RESULTS.md) · [Verification](ma-490-codes/VERIFICATION.json)

### MA-489 · FAIL · 2026-12-29

MA-489 FAIL Learn many then physically compact quantization screen.

Synthetic sparse dictionaries only. [Report](ma-489-codes/RESULTS.md) · [Verification](ma-489-codes/VERIFICATION.json)

### MA-485 · PROMISING · 2026-12-29

MA-485 PROMISING Product expert addresses quantization screen.

Synthetic product addresses only. [Report](ma-485-codes/RESULTS.md) · [Verification](ma-485-codes/VERIFICATION.json)

### MA-480 · NOT ESTABLISHED · 2026-12-29

MA-480 NOT ESTABLISHED Continual signed edit clustering editing screen.

Synthetic continual edit clustering only. [Report](ma-480-edits/RESULTS.md) · [Verification](ma-480-edits/VERIFICATION.json)

### MA-479 · PROMISING · 2026-12-29

MA-479 PROMISING Reversible edit codes editing screen.

Synthetic reversible edits only. [Report](ma-479-edits/RESULTS.md) · [Verification](ma-479-edits/VERIFICATION.json)

### MA-477 · PROMISING · 2026-12-29

MA-477 PROMISING Product compressed edit keys editing screen.

Synthetic edit retrieval only. [Report](ma-477-edits/RESULTS.md) · [Verification](ma-477-edits/VERIFICATION.json)

### MA-474 · FAIL · 2026-12-29

MA-474 FAIL Subject relation factor edits editing screen.

Synthetic compositional facts only. [Report](ma-474-edits/RESULTS.md) · [Verification](ma-474-edits/VERIFICATION.json)

### MA-472 · FAIL · 2026-12-29

MA-472 FAIL Compositional rank-one edits editing screen.

Synthetic associative edits only. [Report](ma-472-edits/RESULTS.md) · [Verification](ma-472-edits/VERIFICATION.json)

### MA-467 · PROMISING · 2026-12-29

MA-467 PROMISING PEFT mechanism gate adapter screen.

Synthetic PEFT mixture only. [Report](ma-467-peft/RESULTS.md) · [Verification](ma-467-peft/VERIFICATION.json)

### MA-465 · FAIL · 2026-12-29

MA-465 FAIL Distill stochastic adapter views adapter screen.

Synthetic stochastic adapters only. [Report](ma-465-peft/RESULTS.md) · [Verification](ma-465-peft/VERIFICATION.json)

### MA-460 · FAIL · 2026-12-29

MA-460 FAIL Module merging after specialization routing screen.

Synthetic module merging only. [Report](ma-460-paths/RESULTS.md) · [Verification](ma-460-paths/VERIFICATION.json)

### MA-459 · PROMISING · 2026-12-29

MA-459 PROMISING Adaptive signed program routing routing screen.

Synthetic supervised routing only. [Report](ma-459-paths/RESULTS.md) · [Verification](ma-459-paths/VERIFICATION.json)

### MA-458 · FAIL · 2026-12-29

MA-458 FAIL Holographic path address routing screen.

Synthetic path binding only. [Report](ma-458-paths/RESULTS.md) · [Verification](ma-458-paths/VERIFICATION.json)

### MA-456 · PROMISING · 2026-12-29

MA-456 PROMISING Mirror path caching routing screen.

Synthetic path caching only. [Report](ma-456-paths/RESULTS.md) · [Verification](ma-456-paths/VERIFICATION.json)

### MA-443 · FAIL · 2026-12-29

MA-443 FAIL Support-conditioned meta initialization meta-learning screen.

Synthetic few-shot regression only. [Report](ma-443-meta/RESULTS.md) · [Verification](ma-443-meta/VERIFICATION.json)

### MA-441 · FAIL · 2026-12-29

MA-441 FAIL Persistent address state SSM screen.

Synthetic address retention only. [Report](ma-441-ssm/RESULTS.md) · [Verification](ma-441-ssm/VERIFICATION.json)

### MA-440 · PROMISING · 2026-12-29

MA-440 PROMISING Continual SSM skill codes SSM screen.

Synthetic continual SSM only. [Report](ma-440-ssm/RESULTS.md) · [Verification](ma-440-ssm/VERIFICATION.json)

### MA-439 · PROMISING · 2026-12-29

MA-439 PROMISING Packet plan state-space decoder SSM screen.

Synthetic binary packet scoring only. [Report](ma-439-ssm/RESULTS.md) · [Verification](ma-439-ssm/VERIFICATION.json)

### MA-438 · PROMISING · 2026-12-29

MA-438 PROMISING Frequency-band S4D views SSM screen.

Synthetic S4D kernels only. [Report](ma-438-ssm/RESULTS.md) · [Verification](ma-438-ssm/VERIFICATION.json)

### MA-435 · PROMISING · 2026-12-29

MA-435 PROMISING Factorized token and domain selective scan SSM screen.

Synthetic selective scan only. [Report](ma-435-ssm/RESULTS.md) · [Verification](ma-435-ssm/VERIFICATION.json)

### MA-433 · FAIL · 2026-12-29

MA-433 FAIL Equilibrium expert bank dynamics screen.

Synthetic linear equilibria only. [Report](ma-433-dynamics/RESULTS.md) · [Verification](ma-433-dynamics/VERIFICATION.json)

### MA-432 · FAIL · 2026-12-29

MA-432 FAIL Continuous-depth packet executor dynamics screen.

Synthetic linear packets only. [Report](ma-432-dynamics/RESULTS.md) · [Verification](ma-432-dynamics/VERIFICATION.json)

### MA-430 · PROMISING · 2026-12-29

MA-430 PROMISING Adaptive-depth Mirror recurrence dynamics screen.

Synthetic adaptive recurrence only. [Report](ma-430-dynamics/RESULTS.md) · [Verification](ma-430-dynamics/VERIFICATION.json)

### MA-428 · PROMISING · 2026-12-29

MA-428 PROMISING Mode addressed equilibria dynamics screen.

Synthetic fixed points only. [Report](ma-428-dynamics/RESULTS.md) · [Verification](ma-428-dynamics/VERIFICATION.json)

### MA-426 · PROMISING · 2026-12-29

MA-426 PROMISING Factorized time and task dynamics latent screen.

Synthetic rotation only. [Report](ma-426-dynamics/RESULTS.md) · [Verification](ma-426-dynamics/VERIFICATION.json)

### MA-423 · NOT ESTABLISHED · 2026-12-29

MA-423 NOT ESTABLISHED Task-free code inference latent screen.

Synthetic latent routing only. [Report](ma-423-latent/RESULTS.md) · [Verification](ma-423-latent/VERIFICATION.json)

### MA-422 · NOT ESTABLISHED · 2026-12-29

MA-422 NOT ESTABLISHED Sparse private corrections to latent functions latent screen.

Synthetic linear functions only. [Report](ma-422-latent/RESULTS.md) · [Verification](ma-422-latent/VERIFICATION.json)

### MA-421 · PROMISING · 2026-12-29

MA-421 PROMISING Local tile codes latent screen.

Synthetic local signals only. [Report](ma-421-latent/RESULTS.md) · [Verification](ma-421-latent/VERIFICATION.json)

### MA-420 · PROMISING · 2026-12-29

MA-420 PROMISING Domain rotary attention latent screen.

Synthetic rotary attention only. [Report](ma-420-latent/RESULTS.md) · [Verification](ma-420-latent/VERIFICATION.json)

### MA-415 · PROMISING · 2026-12-29

MA-415 PROMISING Scale rotation shear composition modulation screen.

Synthetic feature modulation only. [Report](ma-415-modulation/RESULTS.md) · [Verification](ma-415-modulation/VERIFICATION.json)

### MA-414 · PROMISING · 2026-12-29

MA-414 PROMISING Continuous attribute rotation modulation screen.

Synthetic feature modulation only. [Report](ma-414-modulation/RESULTS.md) · [Verification](ma-414-modulation/VERIFICATION.json)

### MA-412 · PROMISING · 2026-12-29

MA-412 PROMISING Sparse binding refinement modulation screen.

Synthetic feature modulation only. [Report](ma-412-modulation/RESULTS.md) · [Verification](ma-412-modulation/VERIFICATION.json)

### MA-410 · NOT ESTABLISHED · 2026-12-29

MA-410 NOT ESTABLISHED Dynamic attention modulation screen.

Synthetic dynamic attention only. [Report](ma-410-modulation/RESULTS.md) · [Verification](ma-410-modulation/VERIFICATION.json)

### MA-409 · PROMISING · 2026-12-29

MA-409 PROMISING CondConv kernel rotations modulation screen.

Synthetic feature modulation only. [Report](ma-409-modulation/RESULTS.md) · [Verification](ma-409-modulation/VERIFICATION.json)

### MA-406 · NOT ESTABLISHED · 2026-12-29

MA-406 NOT ESTABLISHED Modulated attention modulation screen.

Synthetic feature modulation only. [Report](ma-406-modulation/RESULTS.md) · [Verification](ma-406-modulation/VERIFICATION.json)

### MA-404 · PROMISING · 2026-12-29

MA-404 PROMISING Position-conditioned normalization modulation screen.

Synthetic feature modulation only. [Report](ma-404-modulation/RESULTS.md) · [Verification](ma-404-modulation/VERIFICATION.json)

### MA-402 · PROMISING · 2026-12-29

MA-402 PROMISING Selective off-diagonal FiLM modulation screen.

Synthetic feature modulation only. [Report](ma-402-modulation/RESULTS.md) · [Verification](ma-402-modulation/VERIFICATION.json)

### MA-400 · PROMISING · 2026-12-29

MA-400 PROMISING Factorized execution roles composition screen.

Synthetic execution settings only. [Report](ma-400-composition/RESULTS.md) · [Verification](ma-400-composition/VERIFICATION.json)

### MA-398 · PROMISING · 2026-12-29

MA-398 PROMISING Functional embedding compaction embedding screen.

Synthetic token prediction only. [Report](ma-398-embedding/RESULTS.md) · [Verification](ma-398-embedding/VERIFICATION.json)

### MA-396 · PROMISING · 2026-12-29

MA-396 PROMISING Token class rotation embedding screen.

Synthetic token prediction only. [Report](ma-396-embedding/RESULTS.md) · [Verification](ma-396-embedding/VERIFICATION.json)

### MA-394 · PROMISING · 2026-12-29

MA-394 PROMISING Adaptive embedding role tying embedding screen.

Synthetic token prediction only. [Report](ma-394-embedding/RESULTS.md) · [Verification](ma-394-embedding/VERIFICATION.json)

### MA-390 · PROMISING · 2026-12-29

MA-390 PROMISING Hash collision rotations embedding screen.

Synthetic token prediction only. [Report](ma-390-embedding/RESULTS.md) · [Verification](ma-390-embedding/VERIFICATION.json)

### MA-388 · NOT ESTABLISHED · 2026-12-29

MA-388 NOT ESTABLISHED Packet prompt planning prompt screen.

Synthetic prompt retrieval only. [Report](ma-388-prompt/RESULTS.md) · [Verification](ma-388-prompt/VERIFICATION.json)

### MA-387 · FAIL · 2026-12-29

MA-387 FAIL Prompt superposition prompt screen.

Synthetic prompt retrieval only. [Report](ma-387-prompt/RESULTS.md) · [Verification](ma-387-prompt/VERIFICATION.json)

### MA-386 · NOT ESTABLISHED · 2026-12-29

MA-386 NOT ESTABLISHED Task-free prompt mixing prompt screen.

Synthetic prompt retrieval only. [Report](ma-386-prompt/RESULTS.md) · [Verification](ma-386-prompt/VERIFICATION.json)

### MA-384 · PROMISING · 2026-12-29

MA-384 PROMISING Joint prompt retrieval prompt screen.

Synthetic prompt retrieval only. [Report](ma-384-prompt/RESULTS.md) · [Verification](ma-384-prompt/VERIFICATION.json)

### MA-382 · NOT ESTABLISHED · 2026-12-29

MA-382 NOT ESTABLISHED Signed adapter arithmetic adapter screen.

Synthetic adapter mixtures only. [Report](ma-382-adapter/RESULTS.md) · [Verification](ma-382-adapter/VERIFICATION.json)

### MA-380 · PROMISING · 2026-12-29

MA-380 PROMISING Adapter basis fusion adapter screen.

Synthetic adapter mixtures only. [Report](ma-380-adapter/RESULTS.md) · [Verification](ma-380-adapter/VERIFICATION.json)

### MA-378 · FAIL · 2026-12-29

MA-378 FAIL Selective private residuals budget screen.

Synthetic nested FFNs only. [Report](ma-378-budget/RESULTS.md) · [Verification](ma-378-budget/VERIFICATION.json)

### MA-377 · FAIL · 2026-12-29

MA-377 FAIL Matched architecture generators budget screen.

Synthetic nested FFNs only. [Report](ma-377-budget/RESULTS.md) · [Verification](ma-377-budget/VERIFICATION.json)

### MA-376 · FAIL · 2026-12-29

MA-376 FAIL Continuous width coordinate budget screen.

Synthetic nested FFNs only. [Report](ma-376-budget/RESULTS.md) · [Verification](ma-376-budget/VERIFICATION.json)

### MA-373 · NOT ESTABLISHED · 2026-12-29

MA-373 NOT ESTABLISHED Nested FFN gain placement budget screen.

Synthetic nested FFNs only. [Report](ma-373-budget/RESULTS.md) · [Verification](ma-373-budget/VERIFICATION.json)

### MA-370 · FAIL · 2026-12-29

MA-370 FAIL Latency FiLM budget screen.

Synthetic CPU latency targets only. [Report](ma-370-budget/RESULTS.md) · [Verification](ma-370-budget/VERIFICATION.json)

### MA-365 · PROMISING · 2026-12-29

MA-365 PROMISING Depth-calibrated continuation budget screen.

Synthetic sequential classification only. [Report](ma-365-budget/RESULTS.md) · [Verification](ma-365-budget/VERIFICATION.json)

### MA-363 · PROMISING · 2026-12-29

MA-363 PROMISING Sparse residual routing budget screen.

Synthetic budget predictions only. [Report](ma-363-budget/RESULTS.md) · [Verification](ma-363-budget/VERIFICATION.json)

### MA-362 · FAIL · 2026-12-29

MA-362 FAIL Budget-conditioned Transformer budget screen.

Synthetic budget predictions only. [Report](ma-362-budget/RESULTS.md) · [Verification](ma-362-budget/VERIFICATION.json)

### MA-358 · FAIL · 2026-12-29

MA-358 FAIL Iterative key retrieval memory screen.

Synthetic memory predictions only. [Report](ma-358-memory/RESULTS.md) · [Verification](ma-358-memory/VERIFICATION.json)

### MA-354 · PROMISING · 2026-12-29

MA-354 PROMISING Adaptive ensemble compute ensemble screen.

Synthetic ensemble predictions only. [Report](ma-354-ensemble/RESULTS.md) · [Verification](ma-354-ensemble/VERIFICATION.json)

### MA-348 · PROMISING · 2026-12-29

MA-348 PROMISING Personalized expert mixture federated screen.

Synthetic expert mixtures only. [Report](ma-348-fed/RESULTS.md) · [Verification](ma-348-fed/VERIFICATION.json)

### MA-347 · FAIL · 2026-12-29

MA-347 FAIL Signed client bank federated screen.

Synthetic client codes only. [Report](ma-347-fed/RESULTS.md) · [Verification](ma-347-fed/VERIFICATION.json)

### MA-345 · PROMISING · 2026-12-29

MA-345 PROMISING Circular client interpolation federated screen.

Synthetic client interpolation only. [Report](ma-345-fed/RESULTS.md) · [Verification](ma-345-fed/VERIFICATION.json)

### MA-343 · PROMISING · 2026-12-29

MA-343 PROMISING Product-space aggregation federated screen.

Synthetic client updates only. [Report](ma-343-fed/RESULTS.md) · [Verification](ma-343-fed/VERIFICATION.json)

### MA-340 · PROMISING · 2026-12-29

MA-340 PROMISING C4 packet branches packet screen.

Synthetic cyclic paths only. [Report](ma-340-packet/RESULTS.md) · [Verification](ma-340-packet/VERIFICATION.json)

### MA-339 · PROMISING · 2026-12-29

MA-339 PROMISING Aligned task delta composition merge screen.

Synthetic task reconstruction only. [Report](ma-339-merge/RESULTS.md) · [Verification](ma-339-merge/VERIFICATION.json)

### MA-336 · PROMISING · 2026-12-29

MA-336 PROMISING SO2 attention screen.

Synthetic SO2 regression only. [Report](ma-336-attention/RESULTS.md) · [Verification](ma-336-attention/VERIFICATION.json)

### MA-334 · PROMISING · 2026-12-29

MA-334 PROMISING Canonical permutation storage orbit screen.

Synthetic permutations only. [Report](ma-334-orbit/RESULTS.md) · [Verification](ma-334-orbit/VERIFICATION.json)

### MA-329 · FAIL · 2026-12-29

MA-329 FAIL TT prune output screen.

Synthetic soft targets only. [Report](ma-329-output/RESULTS.md) · [Verification](ma-329-output/VERIFICATION.json)

### MA-328 · NOT ESTABLISHED · 2026-12-29

MA-328 NOT ESTABLISHED Adaptive TT ranks output screen.

Synthetic soft targets only. [Report](ma-328-output/RESULTS.md) · [Verification](ma-328-output/VERIFICATION.json)

### MA-326 · NOT ESTABLISHED · 2026-12-29

MA-326 NOT ESTABLISHED TT output heads output screen.

Synthetic soft targets only. [Report](ma-326-output/RESULTS.md) · [Verification](ma-326-output/VERIFICATION.json)

### MA-324 · FAIL · 2026-12-29

MA-324 FAIL TT attention screen.

Synthetic soft targets only. [Report](ma-324-attention/RESULTS.md) · [Verification](ma-324-attention/VERIFICATION.json)

### MA-323 · NOT ESTABLISHED · 2026-12-29

MA-323 NOT ESTABLISHED TT MoE screen.

Synthetic regression only. [Report](ma-323-moe/RESULTS.md) · [Verification](ma-323-moe/VERIFICATION.json)

### MA-321 · PROMISING · 2026-12-29

MA-321 PROMISING tucker attention screen.

Synthetic soft targets only. [Report](ma-321-attention/RESULTS.md) · [Verification](ma-321-attention/VERIFICATION.json)

### MA-317 · FAIL · 2026-12-29

MA-317 FAIL routing intrinsic screen.

Synthetic regression only. [Report](ma-317-intrinsic/RESULTS.md) · [Verification](ma-317-intrinsic/VERIFICATION.json)

### MA-316 · PROMISING · 2026-12-29

MA-316 PROMISING dynamic intrinsic screen.

Synthetic regression only. [Report](ma-316-intrinsic/RESULTS.md) · [Verification](ma-316-intrinsic/VERIFICATION.json)

### MA-313 · PROMISING · 2026-12-29

MA-313 PROMISING layers intrinsic screen.

Synthetic regression only. [Report](ma-313-intrinsic/RESULTS.md) · [Verification](ma-313-intrinsic/VERIFICATION.json)

### MA-310 · FAIL · 2026-12-29

MA-310 FAIL ensemble mimo screen.

Synthetic regression only. [Report](ma-310-mimo/RESULTS.md) · [Verification](ma-310-mimo/VERIFICATION.json)

### MA-308 · FAIL · 2026-12-29

MA-308 FAIL sparse mask screen.

Synthetic regression only. [Report](ma-308-mask/RESULTS.md) · [Verification](ma-308-mask/VERIFICATION.json)

### MA-306 · FAIL · 2026-12-29

MA-306 FAIL holographic mask screen.

Synthetic regression only. [Report](ma-306-mask/RESULTS.md) · [Verification](ma-306-mask/VERIFICATION.json)

### MA-305 · FAIL · 2026-12-29

MA-305 FAIL soft mask screen.

Synthetic regression only. [Report](ma-305-mask/RESULTS.md) · [Verification](ma-305-mask/VERIFICATION.json)

### MA-302 · FAIL · 2026-12-29

MA-302 FAIL cyclic mask screen.

Synthetic regression only. [Report](ma-302-mask/RESULTS.md) · [Verification](ma-302-mask/VERIFICATION.json)

### MA-300 · PROMISING · 2026-12-29

MA-300 PROMISING router continual screen.

Synthetic regression only. [Report](ma-300-continual/RESULTS.md) · [Verification](ma-300-continual/VERIFICATION.json)

### MA-298 · FAIL · 2026-12-29

MA-298 FAIL retention continual screen.

Synthetic regression only. [Report](ma-298-continual/RESULTS.md) · [Verification](ma-298-continual/VERIFICATION.json)

### MA-295 · PROMISING · 2026-12-29

MA-295 PROMISING soup merge screen.

Synthetic regression only. [Report](ma-295-merge/RESULTS.md) · [Verification](ma-295-merge/VERIFICATION.json)

### MA-294 · FAIL · 2026-12-29

MA-294 FAIL ties merge screen.

Synthetic regression only. [Report](ma-294-merge/RESULTS.md) · [Verification](ma-294-merge/VERIFICATION.json)

### MA-293 · PROMISING · 2026-12-29

MA-293 PROMISING arithmetic merge screen.

Synthetic regression only. [Report](ma-293-merge/RESULTS.md) · [Verification](ma-293-merge/VERIFICATION.json)

### MA-291 · PROMISING · 2026-12-29

MA-291 PROMISING plan packet screen.

Synthetic soft targets only. [Report](ma-291-packet/RESULTS.md) · [Verification](ma-291-packet/VERIFICATION.json)

### MA-290 · FAIL · 2026-12-29

MA-290 FAIL transient memory screen.

Synthetic regression only. [Report](ma-290-memory/RESULTS.md) · [Verification](ma-290-memory/VERIFICATION.json)

### MA-289 · FAIL · 2026-12-29

MA-289 FAIL delta memory screen.

Synthetic regression only. [Report](ma-289-memory/RESULTS.md) · [Verification](ma-289-memory/VERIFICATION.json)

### MA-287 · NOT ESTABLISHED · 2026-12-29

MA-287 NOT ESTABLISHED cyclic adapter screen.

Synthetic regression only. [Report](ma-287-adapter/RESULTS.md) · [Verification](ma-287-adapter/VERIFICATION.json)

### MA-285 · PROMISING · 2026-12-29

MA-285 PROMISING hybrid binding screen.

Synthetic regression only. [Report](ma-285-binding/RESULTS.md) · [Verification](ma-285-binding/VERIFICATION.json)

### MA-284 · FAIL · 2026-12-29

MA-284 FAIL monarch MoE screen.

Synthetic regression only. [Report](ma-284-moe/RESULTS.md) · [Verification](ma-284-moe/VERIFICATION.json)

### MA-283 · FAIL · 2026-12-29

MA-283 FAIL mixer Monarch screen.

Synthetic soft targets only. [Report](ma-283-monarch/RESULTS.md) · [Verification](ma-283-monarch/VERIFICATION.json)

### MA-281 · FAIL · 2026-12-29

MA-281 FAIL kron MoE screen.

Synthetic regression only. [Report](ma-281-moe/RESULTS.md) · [Verification](ma-281-moe/VERIFICATION.json)

### MA-280 · NOT ESTABLISHED · 2026-12-29

MA-280 NOT ESTABLISHED kronecker adapter screen.

Synthetic regression only. [Report](ma-280-adapter/RESULTS.md) · [Verification](ma-280-adapter/VERIFICATION.json)

### MA-279 · FAIL · 2026-12-29

MA-279 FAIL composition adapter screen.

Synthetic regression only. [Report](ma-279-adapter/RESULTS.md) · [Verification](ma-279-adapter/VERIFICATION.json)

### MA-277 · PROMISING · 2026-12-29

MA-277 PROMISING int8 quantization screen.

CPU synthetic int8 inference only. [Report](ma-277-quant/RESULTS.md) · [Verification](ma-277-quant/VERIFICATION.json)

### MA-275 · FAIL · 2026-12-29

MA-275 FAIL BOFT attention screen.

Synthetic soft targets only. [Report](ma-275-attention/RESULTS.md) · [Verification](ma-275-attention/VERIFICATION.json)

### MA-270 · NOT ESTABLISHED · 2026-12-29

MA-270 NOT ESTABLISHED IA3 MoE screen.

Synthetic regression only. [Report](ma-270-moe/RESULTS.md) · [Verification](ma-270-moe/VERIFICATION.json)

### MA-269 · FAIL · 2026-12-29

MA-269 FAIL IA3 attention screen.

Synthetic soft targets only. [Report](ma-269-attention/RESULTS.md) · [Verification](ma-269-attention/VERIFICATION.json)

### MA-267 · NOT ESTABLISHED · 2026-12-29

MA-267 NOT ESTABLISHED private adapter screen.

Synthetic regression only. [Report](ma-267-adapter/RESULTS.md) · [Verification](ma-267-adapter/VERIFICATION.json)

### MA-264 · FAIL · 2026-12-29

MA-264 FAIL packet packet screen.

Synthetic soft targets only. [Report](ma-264-packet/RESULTS.md) · [Verification](ma-264-packet/VERIFICATION.json)

### MA-263 · FAIL · 2026-12-29

MA-263 FAIL continual continual screen.

Synthetic regression only. [Report](ma-263-continual/RESULTS.md) · [Verification](ma-263-continual/VERIFICATION.json)

### MA-262 · FAIL · 2026-12-29

MA-262 FAIL heads attention screen.

Synthetic soft targets only. [Report](ma-262-attention/RESULTS.md) · [Verification](ma-262-attention/VERIFICATION.json)

### MA-259 · FAIL · 2026-12-29

MA-259 FAIL unbind context screen.

Synthetic linear maps only. [Report](ma-259-context/RESULTS.md) · [Verification](ma-259-context/VERIFICATION.json)

### MA-256 · FAIL · 2026-12-29

MA-256 FAIL cyclic context screen.

Synthetic linear maps only. [Report](ma-256-context/RESULTS.md) · [Verification](ma-256-context/VERIFICATION.json)

### MA-254 · FAIL · 2026-12-29

MA-254 FAIL slim verifier screen.

Synthetic greedy decoding only. [Report](ma-254-verifier/RESULTS.md) · [Verification](ma-254-verifier/VERIFICATION.json)

### MA-252 · NOT ESTABLISHED · 2026-12-29

MA-252 NOT ESTABLISHED QKV attention screen.

Synthetic soft targets only. [Report](ma-252-attention/RESULTS.md) · [Verification](ma-252-attention/VERIFICATION.json)

### MA-246 · NOT ESTABLISHED · 2026-12-29

MA-246 NOT ESTABLISHED generated-LoRA adapter screen.

Synthetic regression only. [Report](ma-246-adapter/RESULTS.md) · [Verification](ma-246-adapter/VERIFICATION.json)

### MA-243 · NOT ESTABLISHED · 2026-12-29

MA-243 NOT ESTABLISHED MoRE MoE screen.

Synthetic regression only. [Report](ma-243-moe/RESULTS.md) · [Verification](ma-243-moe/VERIFICATION.json)

### MA-242 · FAIL · 2026-12-29

MA-242 FAIL PathMoE MoE screen.

Synthetic regression only. [Report](ma-242-moe/RESULTS.md) · [Verification](ma-242-moe/VERIFICATION.json)

### MA-240 · NOT ESTABLISHED · 2026-12-29

MA-240 NOT ESTABLISHED planar state space screen.

Synthetic operators only. [Report](ma-240-ssm/RESULTS.md) · [Verification](ma-240-ssm/VERIFICATION.json)

### MA-239 · NOT ESTABLISHED · 2026-12-29

MA-239 NOT ESTABLISHED autotuning state space screen.

Synthetic operators only. [Report](ma-239-ssm/RESULTS.md) · [Verification](ma-239-ssm/VERIFICATION.json)

### MA-238 · PROMISING · 2026-12-29

MA-238 PROMISING prefix state space screen.

Synthetic operators only. [Report](ma-238-ssm/RESULTS.md) · [Verification](ma-238-ssm/VERIFICATION.json)

### MA-237 · NOT ESTABLISHED · 2026-12-29

MA-237 NOT ESTABLISHED tensor-block state space screen.

Synthetic operators only. [Report](ma-237-ssm/RESULTS.md) · [Verification](ma-237-ssm/VERIFICATION.json)

### MA-236 · PROMISING · 2026-12-29

MA-236 PROMISING simd state space screen.

Synthetic operators only. [Report](ma-236-ssm/RESULTS.md) · [Verification](ma-236-ssm/VERIFICATION.json)

### MA-235 · FAIL · 2026-12-29

MA-235 FAIL grouping state space screen.

Synthetic operators only. [Report](ma-235-ssm/RESULTS.md) · [Verification](ma-235-ssm/VERIFICATION.json)

### MA-234 · NOT ESTABLISHED · 2026-12-29

MA-234 NOT ESTABLISHED int8 state space screen.

Synthetic operators only. [Report](ma-234-ssm/RESULTS.md) · [Verification](ma-234-ssm/VERIFICATION.json)

### MA-233 · PROMISING · 2026-12-29

MA-233 PROMISING lazy state space screen.

Synthetic operators only. [Report](ma-233-ssm/RESULTS.md) · [Verification](ma-233-ssm/VERIFICATION.json)

### MA-232 · PROMISING · 2026-12-29

MA-232 PROMISING hot state space screen.

Synthetic operators only. [Report](ma-232-ssm/RESULTS.md) · [Verification](ma-232-ssm/VERIFICATION.json)

### MA-231 · FAIL · 2026-12-29

MA-231 FAIL folded state space screen.

Synthetic operators only. [Report](ma-231-ssm/RESULTS.md) · [Verification](ma-231-ssm/VERIFICATION.json)

### MA-230 · PROMISING · 2026-12-29

MA-230 PROMISING fused state space screen.

Synthetic operators only. [Report](ma-230-ssm/RESULTS.md) · [Verification](ma-230-ssm/VERIFICATION.json)

### MA-229 · PROMISING · 2026-12-29

MA-229 PROMISING packed state space screen.

Synthetic operators only. [Report](ma-229-ssm/RESULTS.md) · [Verification](ma-229-ssm/VERIFICATION.json)

### MA-228 · PROMISING · 2026-12-29

MA-228 PROMISING mixed-traces state space screen.

Synthetic operators only. [Report](ma-228-ssm/RESULTS.md) · [Verification](ma-228-ssm/VERIFICATION.json)

### MA-227 · PROMISING · 2026-12-29

MA-227 PROMISING frequency state space screen.

Synthetic operators only. [Report](ma-227-ssm/RESULTS.md) · [Verification](ma-227-ssm/VERIFICATION.json)

### MA-226 · PROMISING · 2026-12-29

MA-226 PROMISING rate state space screen.

Synthetic operators only. [Report](ma-226-ssm/RESULTS.md) · [Verification](ma-226-ssm/VERIFICATION.json)

### MA-225 · PROMISING · 2026-12-29

MA-225 PROMISING transition state space screen.

Synthetic operators only. [Report](ma-225-ssm/RESULTS.md) · [Verification](ma-225-ssm/VERIFICATION.json)

### MA-224 · PROMISING · 2026-12-29

MA-224 PROMISING kernel-rotation state space screen.

Synthetic operators only. [Report](ma-224-ssm/RESULTS.md) · [Verification](ma-224-ssm/VERIFICATION.json)

### MA-223 · PROMISING · 2026-12-29

MA-223 PROMISING state-channels state space screen.

Synthetic operators only. [Report](ma-223-ssm/RESULTS.md) · [Verification](ma-223-ssm/VERIFICATION.json)

### MA-222 · PROMISING · 2026-12-29

MA-222 PROMISING selective state space screen.

Synthetic operators only. [Report](ma-222-ssm/RESULTS.md) · [Verification](ma-222-ssm/VERIFICATION.json)

### MA-221 · PROMISING · 2026-12-29

MA-221 PROMISING static state space screen.

Synthetic operators only. [Report](ma-221-ssm/RESULTS.md) · [Verification](ma-221-ssm/VERIFICATION.json)

### MA-220 · FAIL · 2026-12-29

MA-220 FAIL early-stop distillation screen.

Synthetic operators only. [Report](ma-220-distill/RESULTS.md) · [Verification](ma-220-distill/VERIFICATION.json)

### MA-219 · FAIL · 2026-12-29

MA-219 FAIL adaptive distillation screen.

Synthetic operators only. [Report](ma-219-distill/RESULTS.md) · [Verification](ma-219-distill/VERIFICATION.json)

### MA-218 · PROMISING · 2026-12-29

MA-218 PROMISING calibration distillation screen.

Synthetic operators only. [Report](ma-218-distill/RESULTS.md) · [Verification](ma-218-distill/VERIFICATION.json)

### MA-217 · NOT ESTABLISHED · 2026-12-29

MA-217 NOT ESTABLISHED OOD distillation screen.

Synthetic operators only. [Report](ma-217-distill/RESULTS.md) · [Verification](ma-217-distill/VERIFICATION.json)

### MA-216 · PROMISING · 2026-12-29

MA-216 PROMISING robustness distillation screen.

Synthetic operators only. [Report](ma-216-distill/RESULTS.md) · [Verification](ma-216-distill/VERIFICATION.json)

### MA-215 · FAIL · 2026-12-29

MA-215 FAIL epistemic distillation screen.

Synthetic operators only. [Report](ma-215-distill/RESULTS.md) · [Verification](ma-215-distill/VERIFICATION.json)

### MA-214 · FAIL · 2026-12-29

MA-214 FAIL uncertainty distillation screen.

Synthetic operators only. [Report](ma-214-distill/RESULTS.md) · [Verification](ma-214-distill/VERIFICATION.json)

### MA-213 · FAIL · 2026-12-29

MA-213 FAIL bootstrap distillation screen.

Synthetic operators only. [Report](ma-213-distill/RESULTS.md) · [Verification](ma-213-distill/VERIFICATION.json)

### MA-212 · FAIL · 2026-12-29

MA-212 FAIL disagree distillation screen.

Synthetic operators only. [Report](ma-212-distill/RESULTS.md) · [Verification](ma-212-distill/VERIFICATION.json)

### MA-211 · FAIL · 2026-12-29

MA-211 FAIL agree distillation screen.

Synthetic operators only. [Report](ma-211-distill/RESULTS.md) · [Verification](ma-211-distill/VERIFICATION.json)

### MA-210 · FAIL · 2026-12-29

MA-210 FAIL snapshot distillation screen.

Synthetic operators only. [Report](ma-210-distill/RESULTS.md) · [Verification](ma-210-distill/VERIFICATION.json)

### MA-209 · NOT ESTABLISHED · 2026-12-29

MA-209 NOT ESTABLISHED ensemble distillation screen.

Synthetic operators only. [Report](ma-209-distill/RESULTS.md) · [Verification](ma-209-distill/VERIFICATION.json)

### MA-207 · NOT ESTABLISHED · 2026-12-29

MA-207 NOT ESTABLISHED multi distillation screen.

Synthetic operators only. [Report](ma-207-distill/RESULTS.md) · [Verification](ma-207-distill/VERIFICATION.json)

### MA-206 · NOT ESTABLISHED · 2026-12-29

MA-206 NOT ESTABLISHED one distillation screen.

Synthetic operators only. [Report](ma-206-distill/RESULTS.md) · [Verification](ma-206-distill/VERIFICATION.json)

### MA-205 · FAIL · 2026-12-29

MA-205 FAIL orthogonal-gradient continual adaptation screen.

Synthetic operators only. [Report](ma-205-continual/RESULTS.md) · [Verification](ma-205-continual/VERIFICATION.json)

### MA-204 · FAIL · 2026-12-29

MA-204 FAIL conflict-avoidance continual adaptation screen.

Synthetic operators only. [Report](ma-204-continual/RESULTS.md) · [Verification](ma-204-continual/VERIFICATION.json)

### MA-203 · FAIL · 2026-12-29

MA-203 FAIL natural-gradient continual adaptation screen.

Synthetic operators only. [Report](ma-203-continual/RESULTS.md) · [Verification](ma-203-continual/VERIFICATION.json)

### MA-202 · PROMISING · 2026-12-29

MA-202 PROMISING learning-rate continual adaptation screen.

Synthetic operators only. [Report](ma-202-continual/RESULTS.md) · [Verification](ma-202-continual/VERIFICATION.json)

### MA-201 · FAIL · 2026-12-29

MA-201 FAIL momentum continual adaptation screen.

Synthetic operators only. [Report](ma-201-continual/RESULTS.md) · [Verification](ma-201-continual/VERIFICATION.json)

### MA-200 · PROMISING · 2026-12-29

MA-200 PROMISING preconditioner continual adaptation screen.

Synthetic operators only. [Report](ma-200-continual/RESULTS.md) · [Verification](ma-200-continual/VERIFICATION.json)

### MA-198 · PROMISING · 2026-12-29

MA-198 PROMISING optimizer-state continual adaptation screen.

Synthetic operators only. [Report](ma-198-continual/RESULTS.md) · [Verification](ma-198-continual/VERIFICATION.json)

### MA-197 · FAIL · 2026-12-29

MA-197 FAIL gradient-space continual adaptation screen.

Synthetic operators only. [Report](ma-197-continual/RESULTS.md) · [Verification](ma-197-continual/VERIFICATION.json)

### MA-196 · NOT ESTABLISHED · 2026-12-29

MA-196 NOT ESTABLISHED birth-death continual adaptation screen.

Synthetic operators only. [Report](ma-196-continual/RESULTS.md) · [Verification](ma-196-continual/VERIFICATION.json)

### MA-195 · PROMISING · 2026-12-29

MA-195 PROMISING merge-similar continual adaptation screen.

Synthetic operators only. [Report](ma-195-continual/RESULTS.md) · [Verification](ma-195-continual/VERIFICATION.json)

### MA-194 · PROMISING · 2026-12-29

MA-194 PROMISING split-interference continual adaptation screen.

Synthetic operators only. [Report](ma-194-continual/RESULTS.md) · [Verification](ma-194-continual/VERIFICATION.json)

### MA-193 · PROMISING · 2026-12-29

MA-193 PROMISING unused-allocation continual adaptation screen.

Synthetic operators only. [Report](ma-193-continual/RESULTS.md) · [Verification](ma-193-continual/VERIFICATION.json)

### MA-192 · PROMISING · 2026-12-29

MA-192 PROMISING consolidation continual adaptation screen.

Synthetic operators only. [Report](ma-192-continual/RESULTS.md) · [Verification](ma-192-continual/VERIFICATION.json)

### MA-191 · PROMISING · 2026-12-29

MA-191 PROMISING old-rule-preserving continual adaptation screen.

Synthetic operators only. [Report](ma-191-continual/RESULTS.md) · [Verification](ma-191-continual/VERIFICATION.json)

### MA-190 · PROMISING · 2026-12-29

MA-190 PROMISING mirror-rehearsal continual adaptation screen.

Synthetic operators only. [Report](ma-190-continual/RESULTS.md) · [Verification](ma-190-continual/VERIFICATION.json)

### MA-188 · FAIL · 2026-12-29

MA-188 FAIL new-skill continual adaptation screen.

Synthetic operators only. [Report](ma-188-continual/RESULTS.md) · [Verification](ma-188-continual/VERIFICATION.json)

### MA-187 · PROMISING · 2026-12-29

MA-187 PROMISING new-domain continual adaptation screen.

Synthetic operators only. [Report](ma-187-continual/RESULTS.md) · [Verification](ma-187-continual/VERIFICATION.json)

### MA-185 · PROMISING · 2026-12-29

MA-185 PROMISING superposed-expert-codes binding screen.

Synthetic operators only. [Report](ma-185-binding/RESULTS.md) · [Verification](ma-185-binding/VERIFICATION.json)

### MA-184 · FAIL · 2026-12-29

MA-184 FAIL holographic-address binding screen.

Synthetic operators only. [Report](ma-184-binding/RESULTS.md) · [Verification](ma-184-binding/VERIFICATION.json)

### MA-183 · PROMISING · 2026-12-29

MA-183 PROMISING joint-HRR binding screen.

Synthetic operators only. [Report](ma-183-binding/RESULTS.md) · [Verification](ma-183-binding/VERIFICATION.json)

### MA-182 · PROMISING · 2026-12-29

MA-182 PROMISING Kronecker binding screen.

Synthetic operators only. [Report](ma-182-binding/RESULTS.md) · [Verification](ma-182-binding/VERIFICATION.json)

### MA-180 · FAIL · 2026-12-29

MA-180 FAIL tensor-product binding screen.

Synthetic operators only. [Report](ma-180-binding/RESULTS.md) · [Verification](ma-180-binding/VERIFICATION.json)

### MA-179 · PROMISING · 2026-12-29

MA-179 PROMISING Walsh-Hadamard binding screen.

Synthetic operators only. [Report](ma-179-binding/RESULTS.md) · [Verification](ma-179-binding/VERIFICATION.json)

### MA-178 · PROMISING · 2026-12-29

MA-178 PROMISING Hadamard binding screen.

Synthetic operators only. [Report](ma-178-binding/RESULTS.md) · [Verification](ma-178-binding/VERIFICATION.json)

### MA-177 · PROMISING · 2026-12-29

MA-177 PROMISING sign-permutation binding screen.

Synthetic operators only. [Report](ma-177-binding/RESULTS.md) · [Verification](ma-177-binding/VERIFICATION.json)

### MA-176 · PROMISING · 2026-12-29

MA-176 PROMISING permutation binding screen.

Synthetic operators only. [Report](ma-176-binding/RESULTS.md) · [Verification](ma-176-binding/VERIFICATION.json)

### MA-175 · PROMISING · 2026-12-29

MA-175 PROMISING random-sign binding screen.

Synthetic operators only. [Report](ma-175-binding/RESULTS.md) · [Verification](ma-175-binding/VERIFICATION.json)

### MA-174 · PROMISING · 2026-12-29

MA-174 PROMISING complex-unitary binding screen.

Synthetic operators only. [Report](ma-174-binding/RESULTS.md) · [Verification](ma-174-binding/VERIFICATION.json)

### MA-172 · PROMISING · 2026-12-29

MA-172 PROMISING circular-correlation binding screen.

Synthetic operators only. [Report](ma-172-binding/RESULTS.md) · [Verification](ma-172-binding/VERIFICATION.json)

### MA-170 · FAIL · 2026-12-29

MA-170 FAIL entropy-context quantization screen.

Synthetic operators only. [Report](ma-170-quant/RESULTS.md) · [Verification](ma-170-quant/VERIFICATION.json)

### MA-169 · PROMISING · 2026-12-29

MA-169 PROMISING product-quantization quantization screen.

Synthetic operators only. [Report](ma-169-quant/RESULTS.md) · [Verification](ma-169-quant/VERIFICATION.json)

### MA-168 · PROMISING · 2026-12-29

MA-168 PROMISING dequantization-transform quantization screen.

Synthetic operators only. [Report](ma-168-quant/RESULTS.md) · [Verification](ma-168-quant/VERIFICATION.json)

### MA-167 · PROMISING · 2026-12-29

MA-167 PROMISING quantized-moe quantization screen.

Synthetic operators only. [Report](ma-167-quant/RESULTS.md) · [Verification](ma-167-quant/VERIFICATION.json)

### MA-166 · PROMISING · 2026-12-29

MA-166 PROMISING quantized-lora quantization screen.

Synthetic operators only. [Report](ma-166-quant/RESULTS.md) · [Verification](ma-166-quant/VERIFICATION.json)

### MA-165 · PROMISING · 2026-12-29

MA-165 PROMISING sparse-exceptions quantization screen.

Synthetic operators only. [Report](ma-165-quant/RESULTS.md) · [Verification](ma-165-quant/VERIFICATION.json)

### MA-164 · FAIL · 2026-12-29

MA-164 FAIL centroid-reflections quantization screen.

Synthetic operators only. [Report](ma-164-quant/RESULTS.md) · [Verification](ma-164-quant/VERIFICATION.json)

### MA-163 · PROMISING · 2026-12-29

MA-163 PROMISING cluster-remap quantization screen.

Synthetic operators only. [Report](ma-163-quant/RESULTS.md) · [Verification](ma-163-quant/VERIFICATION.json)

### MA-162 · PROMISING · 2026-12-29

MA-162 PROMISING block-scales quantization screen.

Synthetic operators only. [Report](ma-162-quant/RESULTS.md) · [Verification](ma-162-quant/VERIFICATION.json)

### MA-161 · PROMISING · 2026-12-29

MA-161 PROMISING bitplanes quantization screen.

Synthetic operators only. [Report](ma-161-quant/RESULTS.md) · [Verification](ma-161-quant/VERIFICATION.json)

### MA-159 · PROMISING · 2026-12-29

MA-159 PROMISING codebook-view quantization screen.

Synthetic operators only. [Report](ma-159-quant/RESULTS.md) · [Verification](ma-159-quant/VERIFICATION.json)

### MA-158 · PROMISING · 2026-12-29

MA-158 PROMISING pair-vq quantization screen.

Synthetic operators only. [Report](ma-158-quant/RESULTS.md) · [Verification](ma-158-quant/VERIFICATION.json)

### MA-157 · PROMISING · 2026-12-29

MA-157 PROMISING shared-codebook quantization screen.

Synthetic operators only. [Report](ma-157-quant/RESULTS.md) · [Verification](ma-157-quant/VERIFICATION.json)

### MA-155 · PROMISING · 2026-12-29

MA-155 PROMISING continual retrieval screen.

Synthetic retrieval only. [Report](ma-155-memory/RESULTS.md) · [Verification](ma-155-memory/VERIFICATION.json)

### MA-154 · FAIL · 2026-12-29

MA-154 FAIL head-reuse retrieval screen.

Synthetic retrieval only. [Report](ma-154-memory/RESULTS.md) · [Verification](ma-154-memory/VERIFICATION.json)

### MA-153 · PROMISING · 2026-12-29

MA-153 PROMISING slot-roles retrieval screen.

Synthetic retrieval only. [Report](ma-153-memory/RESULTS.md) · [Verification](ma-153-memory/VERIFICATION.json)

### MA-152 · PROMISING · 2026-12-29

MA-152 PROMISING memory-compression retrieval screen.

Synthetic retrieval only. [Report](ma-152-memory/RESULTS.md) · [Verification](ma-152-memory/VERIFICATION.json)

### MA-151 · PROMISING · 2026-12-29

MA-151 PROMISING working-memory retrieval screen.

Synthetic retrieval only. [Report](ma-151-memory/RESULTS.md) · [Verification](ma-151-memory/VERIFICATION.json)

### MA-150 · NOT ESTABLISHED · 2026-12-29

MA-150 NOT ESTABLISHED temporal retrieval screen.

Synthetic retrieval only. [Report](ma-150-memory/RESULTS.md) · [Verification](ma-150-memory/VERIFICATION.json)

### MA-149 · FAIL · 2026-12-29

MA-149 FAIL top-two retrieval screen.

Synthetic retrieval only. [Report](ma-149-memory/RESULTS.md) · [Verification](ma-149-memory/VERIFICATION.json)

### MA-148 · FAIL · 2026-12-29

MA-148 FAIL paired-rotation retrieval screen.

Synthetic retrieval only. [Report](ma-148-memory/RESULTS.md) · [Verification](ma-148-memory/VERIFICATION.json)

### MA-147 · PROMISING · 2026-12-29

MA-147 PROMISING document-views retrieval screen.

Synthetic retrieval only. [Report](ma-147-memory/RESULTS.md) · [Verification](ma-147-memory/VERIFICATION.json)

### MA-146 · PROMISING · 2026-12-29

MA-146 PROMISING query-bias retrieval screen.

Synthetic retrieval only. [Report](ma-146-memory/RESULTS.md) · [Verification](ma-146-memory/VERIFICATION.json)

### MA-145 · NOT ESTABLISHED · 2026-12-29

MA-145 NOT ESTABLISHED retriever-views retrieval screen.

Synthetic retrieval only. [Report](ma-145-memory/RESULTS.md) · [Verification](ma-145-memory/VERIFICATION.json)

### MA-144 · PROMISING · 2026-12-29

MA-144 PROMISING domain-memory retrieval screen.

Synthetic retrieval only. [Report](ma-144-memory/RESULTS.md) · [Verification](ma-144-memory/VERIFICATION.json)

### MA-143 · PROMISING · 2026-12-29

MA-143 PROMISING fact-episode retrieval screen.

Synthetic retrieval only. [Report](ma-143-memory/RESULTS.md) · [Verification](ma-143-memory/VERIFICATION.json)

### MA-142 · PROMISING · 2026-12-29

MA-142 PROMISING addressing retrieval screen.

Synthetic retrieval only. [Report](ma-142-memory/RESULTS.md) · [Verification](ma-142-memory/VERIFICATION.json)

### MA-141 · PROMISING · 2026-12-29

MA-141 PROMISING memory-views retrieval screen.

Synthetic retrieval only. [Report](ma-141-memory/RESULTS.md) · [Verification](ma-141-memory/VERIFICATION.json)

### MA-140 · PROMISING · 2026-12-29

MA-140 PROMISING candidate-pruning packet screen.

Synthetic packets only. [Report](ma-140-packet/RESULTS.md) · [Verification](ma-140-packet/VERIFICATION.json)

### MA-139 · PROMISING · 2026-12-29

MA-139 PROMISING latent-bank packet screen.

Synthetic packets only. [Report](ma-139-packet/RESULTS.md) · [Verification](ma-139-packet/VERIFICATION.json)

### MA-138 · PROMISING · 2026-12-29

MA-138 PROMISING slot-specialization packet screen.

Synthetic packets only. [Report](ma-138-packet/RESULTS.md) · [Verification](ma-138-packet/VERIFICATION.json)

### MA-137 · FAIL · 2026-12-29

MA-137 FAIL early-exit packet screen.

Synthetic packets only. [Report](ma-137-packet/RESULTS.md) · [Verification](ma-137-packet/VERIFICATION.json)

### MA-136 · PROMISING · 2026-12-29

MA-136 PROMISING adaptive-width packet screen.

Synthetic packets only. [Report](ma-136-packet/RESULTS.md) · [Verification](ma-136-packet/VERIFICATION.json)

### MA-135 · PROMISING · 2026-12-29

MA-135 PROMISING confidence-routing packet screen.

Synthetic packets only. [Report](ma-135-packet/RESULTS.md) · [Verification](ma-135-packet/VERIFICATION.json)

### MA-134 · NOT ESTABLISHED · 2026-12-29

MA-134 NOT ESTABLISHED rollback-resample packet screen.

Synthetic packets only. [Report](ma-134-packet/RESULTS.md) · [Verification](ma-134-packet/VERIFICATION.json)

### MA-133 · PROMISING · 2026-12-29

MA-133 PROMISING branch-packet packet screen.

Synthetic packets only. [Report](ma-133-packet/RESULTS.md) · [Verification](ma-133-packet/VERIFICATION.json)

### MA-132 · PROMISING · 2026-12-29

MA-132 PROMISING phases-views packet screen.

Synthetic packets only. [Report](ma-132-packet/RESULTS.md) · [Verification](ma-132-packet/VERIFICATION.json)

### MA-131 · PROMISING · 2026-12-29

MA-131 PROMISING latent-rules packet screen.

Synthetic pairs only. [Report](ma-131-packet/RESULTS.md) · [Verification](ma-131-packet/VERIFICATION.json)

### MA-130 · PROMISING · 2026-12-29

MA-130 PROMISING rejection-proposals packet screen.

Synthetic pairs only. [Report](ma-130-packet/RESULTS.md) · [Verification](ma-130-packet/VERIFICATION.json)

### MA-128 · FAIL · 2026-12-29

MA-128 FAIL self-consistency packet screen.

Synthetic pairs only. [Report](ma-128-packet/RESULTS.md) · [Verification](ma-128-packet/VERIFICATION.json)

### MA-127 · PROMISING · 2026-12-29

MA-127 PROMISING latent-branches packet screen.

Synthetic pairs only. [Report](ma-127-packet/RESULTS.md) · [Verification](ma-127-packet/VERIFICATION.json)

### MA-126 · PROMISING · 2026-12-29

MA-126 PROMISING beam-candidates packet screen.

Synthetic pairs only. [Report](ma-126-packet/RESULTS.md) · [Verification](ma-126-packet/VERIFICATION.json)

### MA-125 · NOT ESTABLISHED · 2026-12-29

MA-125 NOT ESTABLISHED speculative-streams packet screen.

Synthetic pairs only. [Report](ma-125-packet/RESULTS.md) · [Verification](ma-125-packet/VERIFICATION.json)

### MA-124 · PROMISING · 2026-12-29

MA-124 PROMISING packet-branches packet screen.

Synthetic pairs only. [Report](ma-124-packet/RESULTS.md) · [Verification](ma-124-packet/VERIFICATION.json)

### MA-123 · FAIL · 2026-12-29

MA-123 FAIL MTP-permutation packet screen.

Synthetic pairs only. [Report](ma-123-packet/RESULTS.md) · [Verification](ma-123-packet/VERIFICATION.json)

### MA-122 · PROMISING · 2026-12-29

MA-122 PROMISING macro-token packet screen.

Synthetic pairs only. [Report](ma-122-packet/RESULTS.md) · [Verification](ma-122-packet/VERIFICATION.json)

### MA-120 · FAIL · 2026-12-29

MA-120 FAIL document-boundary positional attention screen.

Synthetic attention only. [Report](ma-120-position/RESULTS.md) · [Verification](ma-120-position/VERIFICATION.json)

### MA-119 · FAIL · 2026-12-29

MA-119 FAIL local-global positional attention screen.

Synthetic attention only. [Report](ma-119-position/RESULTS.md) · [Verification](ma-119-position/VERIFICATION.json)

### MA-118 · PROMISING · 2026-12-29

MA-118 PROMISING period-phase positional attention screen.

Synthetic attention only. [Report](ma-118-position/RESULTS.md) · [Verification](ma-118-position/VERIFICATION.json)

### MA-117 · PROMISING · 2026-12-29

MA-117 PROMISING frequency positional attention screen.

Synthetic attention only. [Report](ma-117-position/RESULTS.md) · [Verification](ma-117-position/VERIFICATION.json)

### MA-115 · NOT ESTABLISHED · 2026-12-29

MA-115 NOT ESTABLISHED joint character prediction screen.

Generated ASCII bigrams only. [Report](ma-115-embedding/RESULTS.md) · [Verification](ma-115-embedding/VERIFICATION.json)

### MA-114 · FAIL · 2026-12-29

MA-114 FAIL output character prediction screen.

Generated ASCII bigrams only. [Report](ma-114-embedding/RESULTS.md) · [Verification](ma-114-embedding/VERIFICATION.json)

### MA-113 · FAIL · 2026-12-29

MA-113 FAIL token_class character prediction screen.

Generated ASCII bigrams only. [Report](ma-113-embedding/RESULTS.md) · [Verification](ma-113-embedding/VERIFICATION.json)

### MA-112 · FAIL · 2026-12-29

MA-112 FAIL domain character prediction screen.

Generated ASCII bigrams only. [Report](ma-112-embedding/RESULTS.md) · [Verification](ma-112-embedding/VERIFICATION.json)

### MA-110 · PROMISING · 2026-12-29

MA-110 PROMISING clusters held-out transfer screen.

Synthetic lookup transfer only. [Report](ma-110-embedding/RESULTS.md) · [Verification](ma-110-embedding/VERIFICATION.json)

### MA-109 · FAIL · 2026-12-29

MA-109 FAIL inverse rotated tying equivalence.

Synthetic lookup transfer only. [Report](ma-109-embedding/RESULTS.md) · [Verification](ma-109-embedding/VERIFICATION.json)

### MA-108 · PROMISING · 2026-12-29

MA-108 PROMISING modality held-out transfer screen.

Synthetic lookup transfer only. [Report](ma-108-embedding/RESULTS.md) · [Verification](ma-108-embedding/VERIFICATION.json)

### MA-107 · PROMISING · 2026-12-29

MA-107 PROMISING language held-out transfer screen.

Synthetic lookup transfer only. [Report](ma-107-embedding/RESULTS.md) · [Verification](ma-107-embedding/VERIFICATION.json)

### MA-106 · PROMISING · 2026-12-29

MA-106 PROMISING domain held-out transfer screen.

Synthetic lookup transfer only. [Report](ma-106-embedding/RESULTS.md) · [Verification](ma-106-embedding/VERIFICATION.json)

### MA-105 · PROMISING · 2026-12-29

MA-105 PROMISING after fixed-update screen.

Synthetic fixed-update mechanism only. [Report](ma-105-ffn/RESULTS.md) · [Verification](ma-105-ffn/VERIFICATION.json)

### MA-104 · PROMISING · 2026-12-29

MA-104 PROMISING before fixed-update screen.

Synthetic fixed-update mechanism only. [Report](ma-104-ffn/RESULTS.md) · [Verification](ma-104-ffn/VERIFICATION.json)

### MA-103 · PROMISING · 2026-12-29

MA-103 PROMISING mixture fixed-update screen.

Synthetic fixed-update mechanism only. [Report](ma-103-ffn/RESULTS.md) · [Verification](ma-103-ffn/VERIFICATION.json)

### MA-102 · FAIL · 2026-12-29

MA-102 FAIL temperature fixed-update screen.

Synthetic fixed-update mechanism only. [Report](ma-102-ffn/RESULTS.md) · [Verification](ma-102-ffn/VERIFICATION.json)

### MA-101 · FAIL · 2026-12-29

MA-101 FAIL soft_threshold fixed-update screen.

Synthetic fixed-update mechanism only. [Report](ma-101-ffn/RESULTS.md) · [Verification](ma-101-ffn/VERIFICATION.json)

### MA-100 · NOT ESTABLISHED · 2026-12-29

MA-100 NOT ESTABLISHED sparse FFN projection screen.

Synthetic fixed-update mechanism only. [Report](ma-100-ffn/RESULTS.md) · [Verification](ma-100-ffn/VERIFICATION.json)

### MA-099 · NOT ESTABLISHED · 2026-12-29

MA-099 NOT ESTABLISHED blocks FFN projection screen.

Synthetic fixed-update mechanism only. [Report](ma-099-ffn/RESULTS.md) · [Verification](ma-099-ffn/VERIFICATION.json)

### MA-098 · PROMISING · 2026-12-29

MA-098 PROMISING groups FFN projection screen.

Synthetic fixed-update mechanism only. [Report](ma-098-ffn/RESULTS.md) · [Verification](ma-098-ffn/VERIFICATION.json)

### MA-097 · PROMISING · 2026-12-29

MA-097 PROMISING SwiGLU_value FFN projection screen.

Synthetic fixed-update mechanism only. [Report](ma-097-ffn/RESULTS.md) · [Verification](ma-097-ffn/VERIFICATION.json)

### MA-096 · FAIL · 2026-12-29

MA-096 FAIL SwiGLU_gate FFN projection screen.

Synthetic fixed-update mechanism only. [Report](ma-096-ffn/RESULTS.md) · [Verification](ma-096-ffn/VERIFICATION.json)

### MA-095 · PROMISING · 2026-12-29

MA-095 PROMISING GLU_gate FFN projection screen.

Synthetic fixed-update mechanism only. [Report](ma-095-ffn/RESULTS.md) · [Verification](ma-095-ffn/VERIFICATION.json)

### MA-094 · FAIL · 2026-12-29

MA-094 FAIL threshold equivalent to bias.

Synthetic fixed-update mechanism only. [Report](ma-094-ffn/RESULTS.md) · [Verification](ma-094-ffn/VERIFICATION.json)

### MA-093 · PROMISING · 2026-12-29

MA-093 PROMISING hidden FFN projection screen.

Synthetic fixed-update mechanism only. [Report](ma-093-ffn/RESULTS.md) · [Verification](ma-093-ffn/VERIFICATION.json)

### MA-092 · PROMISING · 2026-12-29

MA-092 PROMISING W_down FFN projection screen.

Synthetic fixed-update mechanism only. [Report](ma-092-ffn/RESULTS.md) · [Verification](ma-092-ffn/VERIFICATION.json)

### MA-091 · PROMISING · 2026-12-29

MA-091 PROMISING W_up FFN projection screen.

Synthetic fixed-update mechanism only. [Report](ma-091-ffn/RESULTS.md) · [Verification](ma-091-ffn/VERIFICATION.json)

### MA-090 · PROMISING · 2026-12-29

MA-090 PROMISING factorized depth-role rotation screen.

Synthetic fixed-update mechanism only. [Report](ma-090-depth/RESULTS.md) · [Verification](ma-090-depth/VERIFICATION.json)

### MA-089 · NOT ESTABLISHED · 2026-12-29

MA-089 NOT ESTABLISHED pruning misses gain threshold vs merged.

Synthetic frozen-base mechanism only. [Report](ma-089-depth/RESULTS.md) · [Verification](ma-089-depth/VERIFICATION.json)

### MA-088 · FAIL · 2026-12-29

MA-088 FAIL linear depth extrapolation matches generated gate.

Synthetic frozen-base mechanism only. [Report](ma-088-depth/RESULTS.md) · [Verification](ma-088-depth/VERIFICATION.json)

### MA-087 · PROMISING · 2026-12-29

MA-087 PROMISING scalar skip beats binary at equal fp32 layout.

Synthetic frozen-base mechanism only. [Report](ma-087-depth/RESULTS.md) · [Verification](ma-087-depth/VERIFICATION.json)

### MA-085 · PROMISING · 2026-12-29

MA-085 PROMISING block recurrent depth screen.

Synthetic fixed-update mechanism only. [Report](ma-085-depth/RESULTS.md) · [Verification](ma-085-depth/VERIFICATION.json)

### MA-084 · FAIL · 2026-12-29

MA-084 FAIL Q depth-conditioned projection screen.

Synthetic fixed-update mechanism only. [Report](ma-084-depth/RESULTS.md) · [Verification](ma-084-depth/VERIFICATION.json)

### MA-083 · PROMISING · 2026-12-29

MA-083 PROMISING FFN_in depth-conditioned projection screen.

Synthetic fixed-update mechanism only. [Report](ma-083-depth/RESULTS.md) · [Verification](ma-083-depth/VERIFICATION.json)

### MA-082 · NOT ESTABLISHED · 2026-12-29

MA-082 NOT ESTABLISHED shared rank-four depth screen.

Synthetic fixed-update mechanism only. [Report](ma-082-depth/RESULTS.md) · [Verification](ma-082-depth/VERIFICATION.json)

### MA-081 · FAIL · 2026-12-29

MA-081 FAIL stretch matches reciprocal gates.

Synthetic fixed-update mechanism only. [Report](ma-081-depth/RESULTS.md) · [Verification](ma-081-depth/VERIFICATION.json)

### MA-080 · PROMISING · 2026-12-29

MA-080 PROMISING periodic rotation compresses aligned two-step cycle.

Synthetic fixed-update mechanism only. [Report](ma-080-depth/RESULTS.md) · [Verification](ma-080-depth/VERIFICATION.json)

### MA-078 · PROMISING · 2026-12-29

MA-078 PROMISING periodic rotation compresses aligned four-step cycle.

Synthetic fixed-update mechanism only. [Report](ma-078-depth/RESULTS.md) · [Verification](ma-078-depth/VERIFICATION.json)

### MA-077 · PROMISING · 2026-12-29

MA-077 PROMISING two blocks recover aligned eight-step teacher.

Synthetic fixed-update mechanism only. [Report](ma-077-depth/RESULTS.md) · [Verification](ma-077-depth/VERIFICATION.json)

### MA-075 · PROMISING · 2026-12-29

MA-075 PROMISING frozen affine extension beats nearest with zero drift.

Synthetic analytic export. No GPU bandwidth claim. [Report](ma-075-kv/RESULTS.md) · [Verification](ma-075-kv/VERIFICATION.json)

### MA-074 · PROMISING · 2026-12-29

MA-074 PROMISING affine memory improves over hard grouping on aligned geometry.

Synthetic analytic export. No GPU bandwidth claim. [Report](ma-074-kv/RESULTS.md) · [Verification](ma-074-kv/VERIFICATION.json)

### MA-073 · NOT ESTABLISHED · 2026-12-29

MA-073 NOT ESTABLISHED residual saves model bytes but loses private quality.

Synthetic analytic export. No GPU bandwidth claim. [Report](ma-073-kv/RESULTS.md) · [Verification](ma-073-kv/VERIFICATION.json)

### MA-072 · NOT ESTABLISHED · 2026-12-29

MA-072 NOT ESTABLISHED key rotation misses 10% threshold.

Synthetic analytic export. No GPU bandwidth claim. [Report](ma-072-kv/RESULTS.md) · [Verification](ma-072-kv/VERIFICATION.json)

### MA-071 · FAIL · 2026-12-29

MA-071 FAIL product VQ wins pooled centroid comparison.

Synthetic analytic export. No GPU bandwidth claim. [Report](ma-071-kv/RESULTS.md) · [Verification](ma-071-kv/VERIFICATION.json)

### MA-070 · FAIL · 2026-12-29

MA-070 FAIL Hadamard wins pooled int4 comparison.

Synthetic analytic export. No GPU bandwidth claim. [Report](ma-070-kv/RESULTS.md) · [Verification](ma-070-kv/VERIFICATION.json)

### MA-069 · FAIL · 2026-12-29

MA-069 FAIL static folding matches KV.

Synthetic analytic export. No GPU bandwidth claim. [Report](ma-069-kv/RESULTS.md) · [Verification](ma-069-kv/VERIFICATION.json)

### MA-068 · FAIL · 2026-12-29

MA-068 FAIL gated scoring matches K.

Synthetic analytic export. No GPU bandwidth claim. [Report](ma-068-kv/RESULTS.md) · [Verification](ma-068-kv/VERIFICATION.json)

### MA-067 · FAIL · 2026-12-29

MA-067 FAIL gated pooling matches V.

Synthetic analytic export. No GPU bandwidth claim. [Report](ma-067-kv/RESULTS.md) · [Verification](ma-067-kv/VERIFICATION.json)

### MA-066 · FAIL · 2026-12-29

MA-066 FAIL static folding matches KV.

Synthetic analytic export. No GPU bandwidth claim. [Report](ma-066-kv/RESULTS.md) · [Verification](ma-066-kv/VERIFICATION.json)

### MA-065 · FAIL · 2026-12-29

MA-065 FAIL segmented pooling matches V.

Synthetic analytic export. No GPU bandwidth claim. [Report](ma-065-kv/RESULTS.md) · [Verification](ma-065-kv/VERIFICATION.json)

### MA-064 · FAIL · 2026-12-29

MA-064 FAIL static folding matches K.

Synthetic analytic export. No GPU bandwidth claim. [Report](ma-064-kv/RESULTS.md) · [Verification](ma-064-kv/VERIFICATION.json)

### MA-062 · FAIL · 2026-12-29

MA-062 FAIL static folding matches KV.

Synthetic analytic export. No GPU bandwidth claim. [Report](ma-062-kv/RESULTS.md) · [Verification](ma-062-kv/VERIFICATION.json)

### MA-060 · PROMISING · 2026-12-29

MA-060 PROMISING on aligned noisy QKV.

Synthetic known readout. No exact same-byte claim. [Report](ma-060-mix/RESULTS.md) · [Verification](ma-060-mix/VERIFICATION.json)

### MA-059 · PROMISING · 2026-12-29

MA-059 PROMISING for storage vs explicit FP32 masks only on QKV.

Synthetic known readout. No exact same-byte claim. [Report](ma-059-mix/RESULTS.md) · [Verification](ma-059-mix/VERIFICATION.json)

### MA-058 · FAIL · 2026-12-29

MA-058 FAIL on aligned noisy Q.

Synthetic known readout. No exact same-byte claim. [Report](ma-058-mix/RESULTS.md) · [Verification](ma-058-mix/VERIFICATION.json)

### MA-057 · PROMISING · 2026-12-29

MA-057 PROMISING on aligned noisy O.

Synthetic known QKV. No exact same-byte claim. [Report](ma-057-mix/RESULTS.md) · [Verification](ma-057-mix/VERIFICATION.json)

### MA-056 · PROMISING · 2026-12-29

MA-056 PROMISING on aligned noisy QKV.

Synthetic known readout. No exact same-byte claim. [Report](ma-056-mix/RESULTS.md) · [Verification](ma-056-mix/VERIFICATION.json)

### MA-055 · PROMISING · 2026-12-29

MA-055 PROMISING on aligned noisy QKV.

Synthetic known readout. No exact same-byte claim. [Report](ma-055-mix/RESULTS.md) · [Verification](ma-055-mix/VERIFICATION.json)

### MA-054 · PROMISING · 2026-12-29

MA-054 PROMISING on aligned noisy QKV.

Synthetic known readout. No exact same-byte claim. [Report](ma-054-mix/RESULTS.md) · [Verification](ma-054-mix/VERIFICATION.json)

### MA-053 · FAIL · 2026-12-29

MA-053 FAIL on aligned noisy QKV.

Synthetic known readout. No exact same-byte claim. [Report](ma-053-mix/RESULTS.md) · [Verification](ma-053-mix/VERIFICATION.json)

### MA-052 · PROMISING · 2026-12-29

MA-052 PROMISING on aligned noisy QKV.

Synthetic known readout. No exact same-byte claim. [Report](ma-052-mix/RESULTS.md) · [Verification](ma-052-mix/VERIFICATION.json)

### MA-051 · PROMISING · 2026-12-29

MA-051 PROMISING on aligned noisy soft.

Synthetic known readout. No exact same-byte claim. [Report](ma-051-mix/RESULTS.md) · [Verification](ma-051-mix/VERIFICATION.json)

### MA-050 · PROMISING · 2026-12-29

MA-050 PROMISING on aligned noisy top.

Synthetic known readout. No exact same-byte claim. [Report](ma-050-mix/RESULTS.md) · [Verification](ma-050-mix/VERIFICATION.json)

### MA-049 · FAIL · 2026-12-29

MA-049 FAIL on aligned noisy QKV.

Synthetic known readout. No exact same-byte claim. [Report](ma-049-mix/RESULTS.md) · [Verification](ma-049-mix/VERIFICATION.json)

### MA-047 · PROMISING · 2026-12-29

MA-047 PROMISING on aligned noisy QKV.

Synthetic known readout. No exact same-byte claim. [Report](ma-047-mix/RESULTS.md) · [Verification](ma-047-mix/VERIFICATION.json)

### MA-046 · PROMISING · 2026-12-29

MA-046 PROMISING on aligned noisy VO.

Synthetic known QK. No exact same-byte claim. [Report](ma-046-mix/RESULTS.md) · [Verification](ma-046-mix/VERIFICATION.json)

### MA-045 · PROMISING · 2026-12-29

MA-045 PROMISING on aligned noisy QK.

Synthetic known readout. No exact same-byte claim. [Report](ma-045-mix/RESULTS.md) · [Verification](ma-045-mix/VERIFICATION.json)

### MA-044 · PROMISING · 2026-12-29

MA-044 PROMISING on aligned noisy V.

Synthetic known readout. No exact same-byte claim. [Report](ma-044-mix/RESULTS.md) · [Verification](ma-044-mix/VERIFICATION.json)

### MA-043 · PROMISING · 2026-12-29

MA-043 PROMISING on aligned noisy K.

Synthetic known readout. No exact same-byte claim. [Report](ma-043-mix/RESULTS.md) · [Verification](ma-043-mix/VERIFICATION.json)

### MA-042 · PROMISING · 2026-12-28

MA-042 PROMISING under matched noisy Q.

Synthetic known KV. MHA bytes bracketed. [Report](ma-042-mix/RESULTS.md) · [Verification](ma-042-mix/VERIFICATION.json)

### MA-040 · NOT ESTABLISHED · 2026-12-28

MA-040 NOT ESTABLISHED on full bytes. Linear fallback nearly matches.

Known template and separated synthetic regimes. [Report](ma-040-mix/RESULTS.md) · [Verification](ma-040-mix/VERIFICATION.json)

### MA-039 · PROMISING · 2026-12-28

MA-039 PROMISING on mean gate, fragile across seeds.

Duplicated latent rotations only. [Report](ma-039-mix/RESULTS.md) · [Verification](ma-039-mix/VERIFICATION.json)

### MA-038 · FAIL · 2026-12-28

MA-038 FAIL. Ordinary phase products match.

Known rank template, limited angular range. [Report](ma-038-mix/RESULTS.md) · [Verification](ma-038-mix/VERIFICATION.json)

### MA-037 · PROMISING · 2026-12-28

MA-037 PROMISING for matched layer rotations.

Known A B, synthetic noisy weights. [Report](ma-037-mix/RESULTS.md) · [Verification](ma-037-mix/VERIFICATION.json)

### MA-036 · PROMISING · 2026-12-28

MA-036 PROMISING for correlated log norms.

Single synthetic projection. No distinctness claim. [Report](ma-036-mix/RESULTS.md) · [Verification](ma-036-mix/VERIFICATION.json)

### MA-035 · PROMISING · 2026-12-28

MA-035 PROMISING with shared rank-two direction.

Matched scalar modulation, single projection. [Report](ma-035-mix/RESULTS.md) · [Verification](ma-035-mix/VERIFICATION.json)

### MA-034 · PROMISING · 2026-12-28

MA-034 PROMISING for matched learned prompts only.

Single-head synthetic attention. No LM inference. [Report](ma-034-mix/RESULTS.md) · [Verification](ma-034-mix/VERIFICATION.json)

### MA-033 · NOT ESTABLISHED · 2026-12-28

MA-033 NOT ESTABLISHED. Two coefficients win on error.

Learned synthetic templates, fixed budget. [Report](ma-033-mix/RESULTS.md) · [Verification](ma-033-mix/VERIFICATION.json)

### MA-032 · PROMISING · 2026-12-28

MA-032 PROMISING with supplied nonlinear template.

Synthetic Gaussian IO, no base LM. [Report](ma-032-mix/RESULTS.md) · [Verification](ma-032-mix/VERIFICATION.json)

### MA-031 · PROMISING · 2026-12-28

MA-031 PROMISING for prescribed sinusoidal gates only.

Synthetic amplitude and frequency known. [Report](ma-031-mix/RESULTS.md) · [Verification](ma-031-mix/VERIFICATION.json)

### MA-030 · PROMISING · 2026-12-28

MA-030 PROMISING for mixed private ranks on known template.

Synthetic aligned generator. Private bank still wins. [Report](ma-030-mix/RESULTS.md) · [Verification](ma-030-mix/VERIFICATION.json)

### MA-029 · PROMISING · 2026-12-28

MA-029 PROMISING on matched rank-one departures.

Known template. Fully private tasks favor bank. [Report](ma-029-mix/RESULTS.md) · [Verification](ma-029-mix/VERIFICATION.json)

### MA-028 · FAIL · 2026-12-28

MA-028 FAIL. Ordinary fused indexing matches.

Finite rank dictionary. Composition only. [Report](ma-028-mix/RESULTS.md) · [Verification](ma-028-mix/VERIFICATION.json)

### MA-027 · NOT ESTABLISHED · 2026-12-28

MA-027 NOT ESTABLISHED. 2.98% gain misses 5% gate.

Known exact norm and signed generator. [Report](ma-027-mix/RESULTS.md) · [Verification](ma-027-mix/VERIFICATION.json)

### MA-026 · PROMISING · 2026-12-28

MA-026 PROMISING for constrained mixtures, no specific benefit over simplex.

Known synthetic maps. Private targets fail. [Report](ma-026-mix/RESULTS.md) · [Verification](ma-026-mix/VERIFICATION.json)

### MA-025 · FAIL · 2026-12-28

MA-025 FAIL. Native sparse coding matches.

Known synthetic dictionary, no LM. [Report](ma-025-topk/RESULTS.md) · [Verification](ma-025-topk/VERIFICATION.json)

### MA-023 · PROMISING · 2026-12-28

MA-023 PROMISING with exact rotation prior.

Synthetic known factors only. [Report](ma-023-lora/RESULTS.md) · [Verification](ma-023-lora/VERIFICATION.json)

### MA-022 · PROMISING · 2026-12-28

MA-022 PROMISING for known aligned B factor only.

Synthetic noisy weights. No real model task. [Report](ma-022-lora/RESULTS.md) · [Verification](ma-022-lora/VERIFICATION.json)

### MA-021 · PROMISING · 2026-12-28

MA-021 PROMISING only with aligned known template.

Synthetic supervised denoising. Independent adapters need private state. [Report](ma-021-lora/RESULTS.md) · [Verification](ma-021-lora/VERIFICATION.json)

### MA-020 · FAIL · 2026-12-28

MA-020 FAIL vs blend. Identity gate helps only mixed roles.

Known FFN and 16 examples per calibration stage. [Report](ma-020-null/RESULTS.md) · [Verification](ma-020-null/VERIFICATION.json)

### MA-018 · FAIL · 2026-12-28

MA-018 FAIL. SVD matches under exact rank budget.

Frozen known FFN, privileged full control. [Report](ma-018-adaptive/RESULTS.md) · [Verification](ma-018-adaptive/VERIFICATION.json)

### MA-017 · FAIL · 2026-12-28

MA-017 FAIL. Better than direct three, no serialized savings.

Synthetic fixed router. Torch archive alignment. [Report](ma-017-prune/RESULTS.md) · [Verification](ma-017-prune/VERIFICATION.json)

### MA-016 · PROMISING · 2026-12-28

MA-016 PROMISING for aligned pair composition only.

Synthetic teacher favors rotation. Fixed router and update budget. [Report](ma-016-role/RESULTS.md) · [Verification](ma-016-role/VERIFICATION.json)

### MA-1077 · FAIL · 2026-12-28

MA-1077 FAIL. Ephemeral addition outperforms persistent user and rotation.

Sampled ranking only. No privacy guarantee or native HSTU. [Report](ma-1077-session/RESULTS.md) · [Verification](ma-1077-session/VERIFICATION.json)

### MA-1074 · FAIL · 2026-12-28

MA-1074 FAIL. Low optimizer state does not preserve AUC.

Same timeline, three seeds. Dense raw ID controls. [Report](ma-1074-online/RESULTS.md) · [Verification](ma-1074-online/VERIFICATION.json)

### MA-1060 · FAIL · 2026-12-28

MA-1060 FAIL. Confidence temperature wins at equal bytes.

Synthetic one-step. CPU inversion. [Report](ma-1060-ensemble/RESULTS.md) · [Verification](ma-1060-ensemble/VERIFICATION.json)

### MA-1034 · NOT ESTABLISHED · 2026-12-28

MA-1034 NOT ESTABLISHED. No meaningful rotation advantage. Dev selector chose direct twice.

Three sparse DAVIS tracks. CIFAR novel floor. Concurrent CPU load. [Report](ma-1034-visual-suite/RESULTS.md) · [Verification](ma-1034-visual-suite/VERIFICATION.json)

### MA-1054 · FAIL · 2026-12-28

MA-1054 FAIL. Ordinary split exactly matches.

One-step synthetic reflected skew. [Report](ma-1054-tail/RESULTS.md) · [Verification](ma-1054-tail/VERIFICATION.json)

### MA-1044 · NOT ESTABLISHED · 2026-12-28

MA-1044 NOT ESTABLISHED. Fast updates but almost dense exception list.

Synthetic monotone keys, concurrent vision job. [Report](ma-1044-delta/RESULTS.md) · [Verification](ma-1044-delta/VERIFICATION.json)

### MA-1043 · FAIL · 2026-12-28

MA-1043 FAIL for distinct Mirror benefit. Ordinary product matches.

Synthetic ScaNN exact mode. Concurrent load. [Report](ma-1043-shards/RESULTS.md) · [Verification](ma-1043-shards/VERIFICATION.json)

### MA-1032 · FAIL · 2026-12-28

MA-1032 FAIL on synthetic first-mask bridge. Constant pointers suffice.

No pointer diversity. Six frames, intact spatial memory. [Report](ma-1032-bridge/RESULTS.md) · [Verification](ma-1032-bridge/VERIFICATION.json)

### MA-1023 · PROMISING · 2026-12-28

MA-1023 PROMISING for joint readout on related tasks. Native parity exactly matches.

Two-qubit simulation, product labels, synthetic noise. [Report](ma-1023-tournament/RESULTS.md) · [Verification](ma-1023-tournament/VERIFICATION.json)

### MA-1022 · FAIL · 2026-12-28

MA-1022 FAIL for specificity. Compatible measurement reuse is native grouping.

Ideal two-qubit simulation only. [Report](ma-1022-readout/RESULTS.md) · [Verification](ma-1022-readout/VERIFICATION.json)

### MA-1021 · PROMISING · 2026-12-28

MA-1021 PROMISING under matched current probes. Total-shot matching removes accuracy advantage.

Simulated low-rank angle drift. Ordinary PCA calibration. [Report](ma-1021-drift/RESULTS.md) · [Verification](ma-1021-drift/VERIFICATION.json)

### MA-1020 · FAIL · 2026-12-28

MA-1020 FAIL. Topology search helps but native layout portfolio reproduces the gain.

Qiskit compilation and synthetic depolarizing errors only. [Report](ma-1020-compile/RESULTS.md) · [Verification](ma-1020-compile/VERIFICATION.json)

### MA-1019 · FAIL · 2026-12-28

MA-1019 FAIL. Order changes matter but native dispatch matches probabilities and storage.

Ideal block-controlled simulation, no physical qRAM. [Report](ma-1019-order/RESULTS.md) · [Verification](ma-1019-order/VERIFICATION.json)

### MA-1015 · FAIL · 2026-12-28

MA-1015 FAIL. Site rotations lose to shared on mean PSNR, SSIM, bytes and CPU time.

Two-coil synthetic fixture only. [Report](ma-1015-mri/RESULTS.md) · [Verification](ma-1015-mri/VERIFICATION.json)

### MA-1005 · FAIL · 2026-12-28

MA-1005 FAIL. Length scaling trails a smaller sparse radial refit on held metals.

ASE EMT clusters, MACE-MP small only, 20-step NVE. [Report](ma-1005-materials/RESULTS.md) · [Verification](ma-1005-materials/VERIFICATION.json)

### MA-1002 · NOT ESTABLISHED · 2026-12-28

MA-1002 NOT ESTABLISHED. Rank one stays close to independent but misses sparse-control margin.

Four STO-3G functionals, H2 interpolation only. [Report](ma-1002-xc/RESULTS.md) · [Verification](ma-1002-xc/VERIFICATION.json)

### MA-998 · FAIL · 2026-12-28

MA-998 FAIL. Radial dilation and shift miss native embedding and shift-only accuracy.

Synthetic two-site transfer. No pretrained chemistry claim. [Report](ma-998-radial/RESULTS.md) · [Verification](ma-998-radial/VERIFICATION.json)

### MA-995 · PROMISING · 2026-12-28

MA-995 PROMISING. Combined spectral PCA and int8 residuals improve the measured storage-quality frontier.

Spectral localization proxy. No listening or unique Mirror claim. [Report](ma-995-auditory/RESULTS.md) · [Verification](ma-995-auditory/VERIFICATION.json)

### MA-994 · FAIL · 2026-12-28

MA-994 FAIL. Dynamic filter compression meets CPU deadline but misses spectral fidelity.

Measured horizontal trajectories and peak timing proxy only. [Report](ma-994-pose/RESULTS.md) · [Verification](ma-994-pose/VERIFICATION.json)

### MA-993 · PROMISING · 2026-12-28

MA-993 PROMISING. Angular interpolation with spectral PCA compresses measured listener fields.

Log spectra only, no perceptual test. Standard factorization. [Report](ma-993-direction/RESULTS.md) · [Verification](ma-993-direction/VERIFICATION.json)

### MA-992 · FAIL · 2026-12-28

MA-992 FAIL. Latent precision is adequate but shape prediction misses the population baseline.

Measured complete cases, linear autoencoder, spectral direction matching only. [Report](ma-992-shape/RESULTS.md) · [Verification](ma-992-shape/VERIFICATION.json)

### MA-991 · FAIL · 2026-12-28

MA-991 FAIL. Sparse listener offsets miss both nearest and averaged retrieval.

Spectral retrieval screen only. No neural RANF reproduction. [Report](ma-991-listener/RESULTS.md) · [Verification](ma-991-listener/VERIFICATION.json)

### MA-989 · FAIL · 2026-12-28

MA-989 FAIL. Per-block policy selection missed the best fixed ULA rate after overhead.

Synthetic link and assumed power. No device energy claim. [Report](ma-989-frontier/RESULTS.md) · [Verification](ma-989-frontier/VERIFICATION.json)

### MA-986 · FAIL · 2026-12-28

MA-986 FAIL. Neural delta misses linear delta at two-slot delay.

Synthetic angular motion and error-free feedback. [Report](ma-986-temporal/RESULTS.md) · [Verification](ma-986-temporal/VERIFICATION.json)

### MA-988 · PROMISING · 2026-12-28

MA-988 PROMISING. Shared subspace with causal private fallback matches local gated rate at fewer bytes.

Synthetic rank-two sites, orthogonal channels and ideal feedback. [Report](ma-988-fallback/RESULTS.md) · [Verification](ma-988-fallback/VERIFICATION.json)

### MA-987 · FAIL · 2026-12-28

MA-987 FAIL. Phase ramps equal standard steering despite storage savings vs flat tables.

Known synthetic unwrapped phases, FFT-bin mask only. [Report](ma-987-unitary/RESULTS.md) · [Verification](ma-987-unitary/VERIFICATION.json)

### MA-979 · NOT ESTABLISHED · 2026-12-28

MA-979 NOT ESTABLISHED. Stage reuse exact only without pair drift in this sweep.

Fourier simulation with assumed loss and serial slots. [Report](ma-979-cascade/RESULTS.md) · [Verification](ma-979-cascade/VERIFICATION.json)

### MA-978 · PROMISING · 2026-12-28

MA-978 PROMISING. Four-bit residuals suffice only for narrow task variation.

Simulated calibrated settings. Ordinary residual quantization. [Report](ma-978-bits/RESULTS.md) · [Verification](ma-978-bits/VERIFICATION.json)

### MA-977 · FAIL · 2026-12-28

MA-977 FAIL in resident switch model. Equal decoded schedules imply equal changed words.

No physical energy or latency measurement. [Report](ma-977-switch/RESULTS.md) · [Verification](ma-977-switch/VERIFICATION.json)

### MA-976 · FAIL · 2026-12-28

MA-976 FAIL. Sparse codes compress settings but dispersed exceptions need 58 of 64 sites.

Simulation only. No physical power measurement. [Report](ma-976-private/RESULTS.md) · [Verification](ma-976-private/VERIFICATION.json)

### MA-975 · FAIL · 2026-12-28

MA-975 FAIL. Simple quantization retains accuracy with fewer bytes and phase changes.

FFT propagation proxy, no physical switching measurements. [Report](ma-975-stack/RESULTS.md) · [Verification](ma-975-stack/VERIFICATION.json)

### MA-973 · NOT ESTABLISHED · 2026-12-28

MA-973 NOT ESTABLISHED. Common wavelength slope misses task interaction margin.

Synthetic dispersion, wavelength-selective actuation assumed. [Report](ma-973-wave/RESULTS.md) · [Verification](ma-973-wave/VERIFICATION.json)

### MA-972 · NOT ESTABLISHED · 2026-12-28

MA-972 NOT ESTABLISHED. Sparse storage gain only on common support. No measured switching advantage.

Idealized numerical mesh. Thermal hardware unavailable. [Report](ma-972-mesh/RESULTS.md) · [Verification](ma-972-mesh/VERIFICATION.json)

### MA-960 · PROMISING · 2026-12-28

MA-960 PROMISING. Quantized SVD saves 68 bytes vs private int8 but loses retention and time.

Synthetic rank-three screens only, no Mirror-specific gain. [Report](ma-960-benchmark/RESULTS.md) · [Verification](ma-960-benchmark/VERIFICATION.json)

### MA-959 · FAIL · 2026-12-28

MA-959 FAIL. Orbit addresses alone did not recover independent task maps.

Linear C4 lift, fixed addresses. [Report](ma-959-orbit/RESULTS.md) · [Verification](ma-959-orbit/VERIFICATION.json)

### MA-958 · NOT ESTABLISHED · 2026-12-28

MA-958 NOT ESTABLISHED. Marginal accuracy gap below threshold with higher time and calibration error.

Synthetic reflection labels and pooled calibration. [Report](ma-958-consistency/RESULTS.md) · [Verification](ma-958-consistency/VERIFICATION.json)

### MA-957 · FAIL · 2026-12-28

MA-957 FAIL. Steering transfers, paired angles cannot express task-specific radii.

Synthetic C4 patch scores. Unit pairs favor Mirror. [Report](ma-957-cross/RESULTS.md) · [Verification](ma-957-cross/VERIFICATION.json)

### MA-956 · PROMISING · 2026-12-28

MA-956 PROMISING. Four-axis codebook helps versus uniform quantization at 72 bytes.

Clustered synthetic reflections, scalar quantization effect, slower than native. [Report](ma-956-policy/RESULTS.md) · [Verification](ma-956-policy/VERIFICATION.json)

### MA-955 · FAIL · 2026-12-28

MA-955 FAIL. Dense sharing improves over rank two but misses smaller cyclic control.

Synthetic C8 linear layer, finite normalization. [Report](ma-955-symmetry/RESULTS.md) · [Verification](ma-955-symmetry/VERIFICATION.json)

### MA-954 · FAIL · 2026-12-28

MA-954 FAIL. Paired mixing beats gain but misses dense coupling fidelity.

Synthetic e3nn products only. [Report](ma-954-tensor/RESULTS.md) · [Verification](ma-954-tensor/VERIFICATION.json)

### MA-953 · FAIL · 2026-12-28

MA-953 FAIL. Equivariance preserved but hidden pair rotation misses gain accuracy.

Synthetic two-body force kernels, no molecular claim. [Report](ma-953-force/RESULTS.md) · [Verification](ma-953-force/VERIFICATION.json)

### MA-873 · FAIL · 2026-12-28

MA-873 FAIL. Alternating factor inference misses held programs recovered by joint search.

Supervised synthetic primitive fitting. CUDA and prior source holds remain untested. [Report](ma-873-program/RESULTS.md) · [Verification](ma-873-program/VERIFICATION.json)

### MA-843 · FAIL · 2026-12-28

MA-843 FAIL. Threshold clamping matches reversible recall suppression with lower collateral change.

Synthetic output intervention, no memory deletion claim. [Report](ma-843-veto/RESULTS.md) · [Verification](ma-843-veto/VERIFICATION.json)

### MA-798 · FAIL · 2026-12-28

MA-798 FAIL. Recurrent placement helps but static and modular controls beat state-dependent rotation.

Synthetic stable tanh tasks, supplied codes, fixed training budget. [Report](ma-798-dynamics/RESULTS.md) · [Verification](ma-798-dynamics/VERIFICATION.json)

### MA-777 · FAIL · 2026-12-28

MA-777 FAIL. Centered charts miss gated additive transfer despite reduced saturation.

Pythia template holdout, no generation claim. Pause chart-only variants. [Report](ma-777-conditional/RESULTS.md) · [Verification](ma-777-conditional/VERIFICATION.json)

### MA-776 · FAIL · 2026-12-28

MA-776 FAIL. Shared and per-behavior maps collapse to effectively constant translations.

Paired final hidden states only. Not native benchmark replication. [Report](ma-776-chart/RESULTS.md) · [Verification](ma-776-chart/VERIFICATION.json)

### MA-773 · FAIL · 2026-12-28

MA-773 FAIL. Exact inverse cancellation saves work but native simplification matches it.

Synthetic signed schedules, no density claim. [Report](ma-773-inverse/RESULTS.md) · [Verification](ma-773-inverse/VERIFICATION.json)

### MA-758 · FAIL · 2026-12-28

MA-758 FAIL. Early fusion saves matrix operations but misses independent quality.

Single-step digit proxy. Native output fusion matches unfused predictions. [Report](ma-758-compose/RESULTS.md) · [Verification](ma-758-compose/VERIFICATION.json)

### MA-757 · FAIL · 2026-12-28

MA-757 FAIL. Noise phase loses to linear gains on held combinations.

Single-step digit proxy. Pause state phase and redesign composition. [Report](ma-757-noise/RESULTS.md) · [Verification](ma-757-noise/VERIFICATION.json)

### MA-756 · FAIL · 2026-12-28

MA-756 FAIL. State phase loses to static gains on pixel error.

Single-step digit denoising, no native diffusion claim. [Report](ma-756-control/RESULTS.md) · [Verification](ma-756-control/VERIFICATION.json)

### MA-749 · FAIL · 2026-12-28

MA-749 FAIL. Private diagonal outperforms gated rank two for rare relations.

13 rare test links and three model seeds. [Report](ma-749-rare/RESULTS.md) · [Verification](ma-749-rare/VERIFICATION.json)

### MA-746 · FAIL · 2026-12-28

MA-746 FAIL. Phase-only adaptation loses to a full relation vector.

Nations training graph partitions, fixed adaptation budget. [Report](ma-746-fewshot/RESULTS.md) · [Verification](ma-746-fewshot/VERIFICATION.json)

### MA-744 · FAIL · 2026-12-28

MA-744 FAIL. Content-dependent phase does not beat ordinary graph composition.

Transductive Nations. Pause extra message transforms and test new relation generalization. [Report](ma-744-depth/RESULTS.md) · [Verification](ma-744-depth/VERIFICATION.json)

### MA-743 · FAIL · 2026-12-28

MA-743 FAIL. Nonlinear relation folding hurts filtered link ranking.

One graph, fresh seeds only. No full CompGCN claim. [Report](ma-743-message/RESULTS.md) · [Verification](ma-743-message/VERIFICATION.json)

### MA-685 · NOT ESTABLISHED · 2026-12-28

MA-685 NOT ESTABLISHED. Competing-key reflection fails to improve on a simple margin gate.

Synthetic retrieval deltas. No native RRDA claim. [Report](ma-685-veto/RESULTS.md) · [Verification](ma-685-veto/VERIFICATION.json)

### MA-681 · FAIL · 2026-12-28

MA-681 FAIL. Precomputing phase schedules loses throughput on long prefixes.

Synthetic CPU recurrence only. [Report](ma-681-schedule/RESULTS.md) · [Verification](ma-681-schedule/VERIFICATION.json)

### MA-677 · FAIL · 2026-12-28

MA-677 FAIL. Hard routing does not repair folded activations.

Synthetic and fixed budget. Pause folds, see signed branch redesign. [Report](ma-677-signed/RESULTS.md) · [Verification](ma-677-signed/VERIFICATION.json)

### MA-676 · FAIL · 2026-12-28

MA-676 FAIL. Importance pruning misses the fidelity of shifted ReLU and small models.

Synthetic nonlinear adapters only. [Report](ma-676-fold/RESULTS.md) · [Verification](ma-676-fold/VERIFICATION.json)

### MA-664 · FAIL · 2026-12-28

MA-664 FAIL. Two ordered products are cheaper to cache than compose at equal bytes.

Synthetic known operators, no native Mamba claim. [Report](ma-664-order/RESULTS.md) · [Verification](ma-664-order/VERIFICATION.json)

### MA-660 · FAIL · 2026-12-28

MA-660 FAIL. Direct phase observation beats projected updates on aligned streams.

Synthetic prediction, no native TTT claim. [Report](ma-660-phase/RESULTS.md) · [Verification](ma-660-phase/VERIFICATION.json)

### MA-634 · FAIL · 2026-12-28

MA-634 FAIL. Alternating median prototypes miss clean additive structure.

Synthetic edit coding, not a rejection of sparse correction. [Report](ma-634-exceptions/RESULTS.md) · [Verification](ma-634-exceptions/VERIFICATION.json)

### MA-633 · FAIL · 2026-12-28

MA-633 FAIL. Discrete layer registration loses fidelity under dense drift.

Synthetic edits with known one-hot keys. No pretrained MEMIT claim. [Report](ma-633-layer-shifts/RESULTS.md) · [Verification](ma-633-layer-shifts/VERIFICATION.json)

### MA-594 · FAIL · 2026-12-28

MA-594 FAIL. Activation rotations lose to matched gain and mixing.

Synthetic adapters, fixed budget. Prior disposition ab20b8d5 retained. [Report](ma-594-hyperformer-mirror-basis/RESULTS.md) · [Verification](ma-594-hyperformer-mirror-basis/VERIFICATION.json)

### MA-1155 · FAIL · 2026-12-28

MA-1155 FAIL. DCT room offsets miss rank one spectral quality.

Two measured rooms. Fixed carrier, no native benchmark claim. [Report](ma-1155-benchmark/RESULTS.md) · [Verification](ma-1155-benchmark/VERIFICATION.json)

### MA-1154 · FAIL · 2026-12-28

MA-1154 FAIL. Template storage buys fewer useful corrections than private taps.

Observed measured RIR codec only. No geometry interpolation. [Report](ma-1154-echo/RESULTS.md) · [Verification](ma-1154-echo/VERIFICATION.json)

### MA-1153 · NOT ESTABLISHED · 2026-12-28

MA-1153 NOT ESTABLISHED. Contractive code fails to beat direct or silence.

Normalized scalar FIRs and three rooms. Projection inactive. [Report](ma-1153-causal/RESULTS.md) · [Verification](ma-1153-causal/VERIFICATION.json)

### MA-1152 · FAIL · 2026-12-28

MA-1152 FAIL. Fixed scale room code saturates under shift at eight NFE.

Two rooms, normalized envelopes, CPU. No native audiovisual claim. [Report](ma-1152-flow/RESULTS.md) · [Verification](ma-1152-flow/VERIFICATION.json)

### MA-1151 · PROMISING · 2026-12-28

MA-1151 PROMISING on frozen gate only. Matched wall codes explain far more variance.

Synthetic first reflections only, geometry known. No native DANF claim. [Report](ma-1151-foa/RESULTS.md) · [Verification](ma-1151-foa/VERIFICATION.json)

### MA-1150 · FAIL · 2026-12-28

MA-1150 FAIL. Per-pole gains do not recover private low-band magnitudes.

Three calibrated rooms and order zero poles. No native NAMS replication. [Report](ma-1150-poles/RESULTS.md) · [Verification](ma-1150-poles/VERIFICATION.json)

### MA-1149 · PROMISING · 2026-12-28

MA-1149 PROMISING descriptor gate only. Image paths explain DRR gains over distance.

Three held rooms. Material spelling confound. No native TA-RIR or waveform claim. [Report](ma-1149-topology/RESULTS.md) · [Verification](ma-1149-topology/VERIFICATION.json)

### MA-1148 · FAIL · 2026-12-28

MA-1148 FAIL. Explicit envelope recovers decay. Room-only beats source and channel factors on LSD.

Two measured configurations, angular IDs and channels. [Report](ma-1148-grid/RESULTS.md) · [Verification](ma-1148-grid/VERIFICATION.json)

### MA-1146 · FAIL · 2026-12-28

MA-1146 FAIL. Spectral-only codes fail to reproduce decay in two screens. Redesign for time structure.

One held RWCP room, channel IDs only. [Report](ma-1146-field/RESULTS.md) · [Verification](ma-1146-field/VERIFICATION.json)

### MA-1147 · FAIL · 2026-12-28

MA-1147 FAIL. Sparse spectral correction misses dense and retrieval selects anechoic source for office.

One held RWCP office. Angular transfer proxy. [Report](ma-1147-room-retrieval/RESULTS.md) · [Verification](ma-1147-room-retrieval/VERIFICATION.json)

### MA-1145 · NOT ESTABLISHED · 2026-12-28

MA-1145 NOT ESTABLISHED. Paired balance task within mean tolerance, no native legged evidence.

One hinge model, two integrators. No hardware safety conclusion. [Report](ma-1145-sim-transfer/RESULTS.md) · [Verification](ma-1145-sim-transfer/VERIFICATION.json)

### MA-1144 · NOT ESTABLISHED · 2026-12-28

MA-1144 NOT ESTABLISHED. Refresh less often improves CPU time but adds persistent writes. Rank one stronger.

Cart proxy. No joule measurements. [Report](ma-1144-budget/RESULTS.md) · [Verification](ma-1144-budget/VERIFICATION.json)

### MA-1143 · NOT ESTABLISHED · 2026-12-28

MA-1143 NOT ESTABLISHED. Marginal return improvement below gate. No bytes saved.

Heuristic privileged teacher, no CTS replication. [Report](ma-1143-student/RESULTS.md) · [Verification](ma-1143-student/VERIFICATION.json)

### MA-1142 · FAIL · 2026-12-28

MA-1142 FAIL. Slip improves over fixed brake in every seed. Stress fallback exceeds 15 percent.

Single wheel, extreme success floor. [Report](ma-1142-fallback/RESULTS.md) · [Verification](ma-1142-fallback/VERIFICATION.json)

### MA-1140 · NOT ESTABLISHED · 2026-12-28

MA-1140 NOT ESTABLISHED. Physical span explains compression. Energy accuracy worse than full.

Linear synthetic graphs with per-body calibration. [Report](ma-1140-morphology/RESULTS.md) · [Verification](ma-1140-morphology/VERIFICATION.json)

### MA-1139 · FAIL · 2026-12-28

MA-1139 FAIL. Matched gain wins return. Repeated seed-sensitive slip losses motivate morphology transfer instead.

Simulated wheel and frozen GRU only. [Report](ma-1139-recurrent/RESULTS.md) · [Verification](ma-1139-recurrent/VERIFICATION.json)

### MA-1138 · FAIL · 2026-12-28

MA-1138 FAIL. Better return but mean slip worse than contrastive. One seed drives miss.

Single wheel proxy, no native CoRMA claim. [Report](ma-1138-contact/RESULTS.md) · [Verification](ma-1138-contact/VERIFICATION.json)

### MA-1137 · FAIL · 2026-12-28

MA-1137 FAIL. Compression loss persists with perfect identification. Retire global rank truncation for contact tests.

Two-rate simulated tracking only. [Report](ma-1137-osi/RESULTS.md) · [Verification](ma-1137-osi/VERIFICATION.json)

### MA-1136 · FAIL · 2026-12-28

MA-1136 FAIL screen. Scalar adaptation slower to recover than explicit system ID.

One-axis simulation only. No native legged evidence. [Report](ma-1136-history/RESULTS.md) · [Verification](ma-1136-history/VERIFICATION.json)

### MA-1135 · NOT ESTABLISHED · 2026-12-28

MA-1135 NOT ESTABLISHED. Two-coordinate code dominates full on mean quality and storage only. Fixed basis loses.

One enrolled phone, reused captures and no native comparison. [Report](ma-1135-camera-frontier/RESULTS.md) · [Verification](ma-1135-camera-frontier/VERIFICATION.json)

### MA-1134 · NOT ESTABLISHED · 2026-12-28

MA-1134 NOT ESTABLISHED. Radial residual beats PCA on this axial stack. No native zoom or field evidence.

One microscope calibration, synthetic restoration. [Report](ma-1134-focus/RESULTS.md) · [Verification](ma-1134-focus/VERIFICATION.json)

### MA-1133 · FAIL · 2026-12-28

MA-1133 FAIL screen. No profile gain over local noise conditioning. Simple mean wins on two smoother crops.

Four ISO400 crops from three scenes. No native replication. [Report](ma-1133-raw-noise/RESULTS.md) · [Verification](ma-1133-raw-noise/VERIFICATION.json)

### MA-1132 · FAIL · 2026-12-28

MA-1132 FAIL. Reduced round-trip error does not ensure paired reconstruction. Separate codes improve inverse for 48 B.

Three cameras, pooled patches and CPU proxy. [Report](ma-1132-cycle/RESULTS.md) · [Verification](ma-1132-cycle/VERIFICATION.json)

### MA-1130 · FAIL · 2026-12-28

MA-1130 FAIL. Rank one neutral deficit .316 exceeds .25 gate. Edit response better in all seeds.

CPU staged proxy, synthetic edits and reused captures. [Report](ma-1130-stage-code/RESULTS.md) · [Verification](ma-1130-stage-code/VERIFICATION.json)

### MA-1129 · FAIL · 2026-12-28

MA-1129 FAIL screen. Rare exception worse than plain rank two. Rank four saves transient bits but costs 184 more model bytes.

CPU proxy only. Mandatory mobile and native evidence outstanding. [Report](ma-1129-local-isp/RESULTS.md) · [Verification](ma-1129-local-isp/VERIFICATION.json)

### MA-1128 · FAIL · 2026-12-28

MA-1128 FAIL. Global offset lower CIE76 and cost in both directions.

Two devices and pooled JPEG subset. No native MetaISP claim. [Report](ma-1128-style-code/RESULTS.md) · [Verification](ma-1128-style-code/VERIFICATION.json)

### MA-1131 · FAIL · 2026-12-28

MA-1131 FAIL. Nine local anchors beat affine residual codes in both errors and total bytes.

One held TESS camera with detector response. Synthetic restoration only. [Report](ma-1131-prf-field/RESULTS.md) · [Verification](ma-1131-prf-field/VERIFICATION.json)

### MA-1126 · FAIL · 2026-12-28

MA-1126 FAIL. Second forward loss to gain. Retire pointwise rotations and change to spatial lens model.

Six S7 samples. Small proxy only. No native ParamISP rejection. [Report](ma-1126-exif-view/RESULTS.md) · [Verification](ma-1126-exif-view/VERIFICATION.json)

### MA-1127 · FAIL · 2026-12-28

MA-1127 FAIL. Opposite direction tradeoff on D90 at 2892 B. Rotation slower.

ParamISP sample proxy. No native Uni-ISP or synchronized FiveCam. [Report](ma-1127-camera-view/RESULTS.md) · [Verification](ma-1127-camera-view/VERIFICATION.json)

### MA-1125 · NOT ESTABLISHED · 2026-12-28

MA-1125 NOT ESTABLISHED. PairRE leads MRR. Complex basis faster and better for 128 B extra.

CPU sampled transductive screen. No tuned native or unseen relation result. [Report](ma-1125-kg-pareto/RESULTS.md) · [Verification](ma-1125-kg-pareto/VERIFICATION.json)

### MA-1124 · PROMISING · 2026-12-28

MA-1124 PASS for invariance only. No new functions in either model.

Frozen Nations embeddings. Joint diagonal phase group. [Report](ma-1124-gauge/RESULTS.md) · [Verification](ma-1124-gauge/VERIFICATION.json)

### MA-1122 · FAIL · 2026-12-28

MA-1122 FAIL. Product composition beats rotations at lower cost. No-message beats View in all three splits.

One directed layer with symmetric decoder. [Report](ma-1122-edge-message/RESULTS.md) · [Verification](ma-1122-edge-message/VERIFICATION.json)

### MA-1119 · FAIL · 2026-12-28

MA-1119 FAIL. Ordered View loses to last-only on both lengths. High destination popularity bias.

Composition over known edges. Frequency diagnostic post-hoc. [Report](ma-1119-quaternion-path/RESULTS.md) · [Verification](ma-1119-quaternion-path/VERIFICATION.json)

### MA-1118 · FAIL · 2026-12-28

MA-1118 FAIL. Additive context beats rotation on every split. Same payload cost.

Nations family-name proxy and overlapping splits. [Report](ma-1118-tensor-context/RESULTS.md) · [Verification](ma-1118-tensor-context/VERIFICATION.json)

### MA-1117 · FAIL · 2026-12-28

MA-1117 FAIL. View loses overall and many-to-many while one-to-many gains on three splits.

Small overlapping geographic panels. Exploratory subgroup. [Report](ma-1117-two-sided/RESULTS.md) · [Verification](ma-1117-two-sided/VERIFICATION.json)

### MA-1116 · FAIL · 2026-12-28

MA-1116 FAIL. Private corrections lose to uncorrected domain phases across three geographic splits.

Designed head-region proxy. Same Nations graph. [Report](ma-1116-domain-rotate/RESULTS.md) · [Verification](ma-1116-domain-rotate/VERIFICATION.json)

### MA-1121 · FAIL · 2026-12-28

MA-1121 FAIL. Shared4 beats RotatE on average with fewer bytes but misses independent4 quality gates.

Restricted real channels. Same Nations split. No domain generalization. [Report](ma-1121-kraus/RESULTS.md) · [Verification](ma-1121-kraus/VERIFICATION.json)

### MA-1123 · FAIL · 2026-12-28

MA-1123 FAIL. PairRE target and aggregate losses exceed gate. Projection helps overfit full but trails TuckER.

Nations, no time or domain split. [Report](ma-1123-kg-private/RESULTS.md) · [Verification](ma-1123-kg-private/VERIFICATION.json)

### MA-1115 · PROMISING · 2026-12-28

MA-1115 PROMISING numerical diagnostic only. Product methods preserve float64 decisions. float32 stress fails.

Planted common directions. No capacity or optimizer result. [Report](ma-1115-gauge-suite/RESULTS.md) · [Verification](ma-1115-gauge-suite/VERIFICATION.json)

### MA-1114 · NOT ESTABLISHED · 2026-12-28

MA-1114 NOT ESTABLISHED. Dense joint cores lead at intermediate counts only. Independent rank two leads at ten.

Nested digit tasks and CPU only. [Report](ma-1114-break-even/RESULTS.md) · [Verification](ma-1114-break-even/VERIFICATION.json)

### MA-1113 · FAIL · 2026-12-28

MA-1113 FAIL. Group masks halve binary adapter bytes at high quality cost.

Post-training conversion. Energy unavailable. [Report](ma-1113-binary-carrier/RESULTS.md) · [Verification](ma-1113-binary-carrier/VERIFICATION.json)

### MA-1112 · NOT ESTABLISHED · 2026-12-28

MA-1112 NOT ESTABLISHED. CPU alias verified. Long-context GPU controls missing.

Synthetic prefixes, array counts only. [Report](ma-1112-cache-alias/RESULTS.md) · [Verification](ma-1112-cache-alias/VERIFICATION.json)

### MA-1111 · FAIL · 2026-12-28

MA-1111 FAIL. Full residual and replay exact, rank16 still misses error bound.

Synthetic CPU attention only. [Report](ma-1111-neutral-cache/RESULTS.md) · [Verification](ma-1111-neutral-cache/VERIFICATION.json)

### MA-1110 · NOT ESTABLISHED · 2026-12-28

MA-1110 NOT ESTABLISHED. First-layer lazy hybrid matches native to 1.34e-15. Full neutral reuse error .350.

Synthetic two-layer CPU screen only. [Report](ma-1110-kv-provenance/RESULTS.md) · [Verification](ma-1110-kv-provenance/VERIFICATION.json)

### MA-1109 · NOT ESTABLISHED · 2026-12-28

MA-1109 NOT ESTABLISHED. Held-pair View NLL .678 versus .616 dense and .800 wrong prompt.

Fixed English template. No language-model transfer. [Report](ma-1109-text-generator/RESULTS.md) · [Verification](ma-1109-text-generator/VERIFICATION.json)

### MA-1108 · FAIL · 2026-12-28

MA-1108 FAIL. Canonical improves over raw factor routes but loses to principal span on NLL.

Known tasks, held fits. Full offline query updates. [Report](ma-1108-routing/RESULTS.md) · [Verification](ma-1108-routing/VERIFICATION.json)

### MA-1107 · NOT ESTABLISHED · 2026-12-28

MA-1107 NOT ESTABLISHED. Five gauge trials per seed stable. Unicast erases shared storage savings.

Weak local fit. Single simulated round. [Report](ma-1107-federated/RESULTS.md) · [Verification](ma-1107-federated/VERIFICATION.json)

### MA-1106 · NOT ESTABLISHED · 2026-12-28

MA-1106 NOT ESTABLISHED. The parity base opposes the signed contrasts. Raw logit subtraction wins.

Fixed even-positive orientation. Post-hoc checks separate. [Report](ma-1106-interference/RESULTS.md) · [Verification](ma-1106-interference/VERIFICATION.json)

### MA-1105 · FAIL · 2026-12-28

MA-1105 FAIL. Private residuals restore retention but do not beat independent SVD. Covariance adds 32768 bytes.

Online compression after fit. Shared inputs across tasks. [Report](ma-1105-continual/RESULTS.md) · [Verification](ma-1105-continual/VERIFICATION.json)

### MA-1104 · FAIL · 2026-12-28

MA-1104 FAIL. TT rotation misses .01 margin over equal-byte gain. Private rank one beats TT5 at fewer bytes.

Tiny vision transformer, fixed update budget. [Report](ma-1104-global-tt/RESULTS.md) · [Verification](ma-1104-global-tt/VERIFICATION.json)

### MA-1103 · FAIL · 2026-12-28

MA-1103 FAIL. Rotation after sparse composition loses to gain and native VB.

CPU digit tasks. No GPU timings or capacity claim. [Report](ma-1103-vector-bank/RESULTS.md) · [Verification](ma-1103-vector-bank/VERIFICATION.json)

### MA-1102 · FAIL · 2026-12-28

MA-1102 FAIL. Strict source separation. View loses to principal span and independent rank one.

Digits, fixed Adam budget, no asymptotic capacity claim. [Report](ma-1102-cold-start/RESULTS.md) · [Verification](ma-1102-cold-start/VERIFICATION.json)

### MA-1101 · NOT ESTABLISHED · 2026-12-28

MA-1101 NOT ESTABLISHED. Averaging digit updates fails composition floor. CtM4 cheaper and more accurate than diagonal retrieval.

Small parity MLP. No learned merge weights. [Report](ma-1101-adapter-merge/RESULTS.md) · [Verification](ma-1101-adapter-merge/VERIFICATION.json)

### MA-1100 · NOT ESTABLISHED · 2026-12-28

MA-1100 NOT ESTABLISHED. Clustered dense restores synthetic residuals, diagonal View error exceeds .92.

Oracle family IDs. No GPU or language TTFT. [Report](ma-1100-adapter-serving/RESULTS.md) · [Verification](ma-1100-adapter-serving/VERIFICATION.json)

### MA-1099 · FAIL · 2026-12-28

MA-1099 FAIL. G24 loses held digit accuracy to the dense core despite saving 2560 bytes per ten tasks.

Parity MLP. Fixed updates. No convergence or capacity claim. [Report](ma-1099-structured-core/RESULTS.md) · [Verification](ma-1099-structured-core/VERIFICATION.json)

### MA-1098 · FAIL · 2026-12-27

MA-1098 FAIL. The pretrained spectral core beats diagonal but loses to equal-byte rank one.

Digit parity base. Post-hoc projection errors bound weights only. [Report](ma-1098-base-spectrum/RESULTS.md) · [Verification](ma-1098-base-spectrum/VERIFICATION.json)

### MA-1096 · FAIL · 2026-12-27

MA-1096 FAIL. No gauge flips. Diagonal task codes lose 32.68 points on four held digit tasks.

Small parity MLP. Fixed budget. Truncation requires full training. [Report](ma-1096-natural-lora/RESULTS.md) · [Verification](ma-1096-natural-lora/VERIFICATION.json)

### MA-1095 · NOT ESTABLISHED · 2026-12-27

MA-1095 NOT ESTABLISHED. Neither trunk clears the bidirectional gate. 13 of 63 archived View points on within-panel storage-quality fronts.

Missing GPU and three matched trunks. Different source thresholds. No pooling across archived tasks. [Report](ma-1095-eo-tournament/RESULTS.md) · [Verification](ma-1095-eo-tournament/VERIFICATION.json)

### MA-1094 · FAIL · 2026-12-27

MA-1094 FAIL. On 32 paired sites View optical MAE 1.065 vs affine .858. Occlusion increased optical center error and acceptance from 25 to 27 sites.

Synthetic occlusion and two draws. Generated channels are estimates. No cross-sensor information recovery claim. [Report](ma-1094-sensor-validity/RESULTS.md) · [Verification](ma-1094-sensor-validity/VERIFICATION.json)

### MA-1093 · NOT ESTABLISHED · 2026-12-27

MA-1093 NOT ESTABLISHED. Exact compiled mIoU .18342/.17564. View needed 512 private rows vs gain 256 at .005 target tolerance. Full synthetic sweep retained.

Weak real support, synthetic kernel cosine only. No hardware continuum claim. [Report](ma-1093-sensor-residual/RESULTS.md) · [Verification](ma-1093-sensor-residual/VERIFICATION.json)

### MA-1092 · FAIL · 2026-12-27

MA-1092 FAIL. DOFA sparse F1 .70686 View vs .66121 matched gate and .84806 independent. Incremental bytes 5012 View vs 5014 FP16 independent replay.

Known task identity on EuroSAT only. Precision replay descriptive. No cross-sensor claim. [Report](ma-1092-sparse-landcover/RESULTS.md) · [Verification](ma-1092-sparse-landcover/VERIFICATION.json)

### MA-1091 · NOT ESTABLISHED · 2026-12-27

MA-1091 NOT ESTABLISHED. Prithvi change F1 .25547 View vs .26963 native and .33395 always positive. Seasonal false positives 30.43% View vs 29.76% same-byte gate.

Annual CDL presence flips at 600 m only. No event mask or intra-year ground truth. [Report](ma-1091-season-change/RESULTS.md) · [Verification](ma-1091-season-change/VERIFICATION.json)

### MA-1090 · FAIL · 2026-12-27

MA-1090 FAIL. AVIRIS F1 .44713 View vs .42652 native, .51623 linear and .53363 static center replay. View saves 21.38% total bytes vs native.

Median calibration. Static center is descriptive and limited to corresponding slots. No full response reconstruction. [Report](ma-1090-hyperspectral/RESULTS.md) · [Verification](ma-1090-hyperspectral/VERIFICATION.json)

### MA-1089 · FAIL · 2026-12-27

MA-1089 FAIL. AnySat PASTIS-HD 3x and 4x mIoU .14891 View vs .14702 native and .14913 pooled. Refit reproduced 114 payload hashes.

Synthetic coarsening and prior benchmark sites. Sensor-specific margin reverses under site deletion. [Report](ma-1089-anysat-scale/RESULTS.md) · [Verification](ma-1089-anysat-scale/VERIFICATION.json)

### MA-1088 · FAIL · 2026-12-27

MA-1088 FAIL. L to S and S to L mIoU .15110/.15496 View vs .18870/.21494 source substitution. Weight-only swap recovered most of the gain. All 528 original confusion matrices replayed.

Downstream holdout only. Four matched bands, reused scenes, pretraining exposure possible. Swaps descriptive. [Report](ma-1088-sensor-holdout/RESULTS.md) · [Verification](ma-1088-sensor-holdout/VERIFICATION.json)

### MA-1087 · FAIL · 2026-12-27

MA-1087 FAIL. EuroSAT DOFA View .54246 vs gate .54695 and rank4 .55176 on unseen masks. With matched mask exposure View .77941, gate .77914 and private .78074.

Grouped training masks rank four. Known-mask replay descriptive only. Single sensor simulated missingness. [Report](ma-1087-missing-bands/RESULTS.md) · [Verification](ma-1087-missing-bands/VERIFICATION.json)

### MA-1086 · PROMISING · 2026-12-27

MA-1086 PROMISING by partial gate. 512 held cells, four tasks. View .68080 vs independent .67967 and flipped .64332. Rank three .71016 dominates View at 137224 vs 137432 total bytes.

One year, spatially clustered. Independent task margin reverses by seed and range deletion. No Mirror-specific gain. [Report](ma-1086-alphaearth-readout/RESULTS.md) · [Verification](ma-1086-alphaearth-readout/VERIFICATION.json)

### MA-1085 · FAIL · 2026-12-27

MA-1085 FAIL. Prithvi TL tower site macro F1 .54109 View vs .54937 native and .58007 rank three. Quarter alone matched all 477 decisions.

Single frame GPP proxy. 159 observations in 2020, platform imbalance. No temporal sequence or segmentation claim. [Report](ma-1085-prithvi-season/RESULTS.md) · [Verification](ma-1085-prithvi-season/VERIFICATION.json)

### MA-1084 · FAIL · 2026-12-27

MA-1084 FAIL. View radar/optical MAE .62160/1.44751 vs native .63201/1.55867. Same-byte free block .61852 radar and reversed rotation 1.37057 optical beat it. Two-direction bytes down 0.496%.

64px windows, four diffusion steps, one draw, acquisition gaps up to seven days. No full-budget FID or speed claim. [Report](ma-1084-terramind-translation/RESULTS.md) · [Verification](ma-1084-terramind-translation/VERIFICATION.json)

### MA-1083 · NOT ESTABLISHED · 2026-12-27

MA-1083 NOT ESTABLISHED. After correcting the readout normalization axis, 37 new Sen1Floods11 sites scored .76555 View, .79415 native, .81381 rank12. View plus private rank48 .83026 vs matched ordinary rank60 .82634 with interval crossing zero. Connector savings 46.87%, deployment 1.71%.

Original scoring invalid and preserved separately. New sample below site and event minima. Both new and replay samples miss pre-fusion retrieval support. No Mirror-specific claim. [Report](ma-1083-croma-bridges/RESULTS.md) · [Verification](ma-1083-croma-bridges/VERIFICATION.json)

### MA-1082 · FAIL · 2026-12-27

MA-1082 FAIL. Orthogonal band mixing with a shared convolution costs 1,189,272 B and scores .77971 F1. Simple tying costs 120 B less and scores .78416. Native .80264. Reversing the coordinate costs .43014 F1 but does not establish superiority over tying.

EuroSAT spatial subset, 335 images and 94 cells, missing pasture and only 15 highway images. Official Base uses 12 heads, release metadata 16. Native sensitivity only. No temporal claim. [Report](ma-1082-satmae-band-projection/RESULTS.md) · [Verification](ma-1082-satmae-band-projection/VERIFICATION.json)

### MA-1081 · NOT ESTABLISHED · 2026-12-27

MA-1081 NOT ESTABLISHED. Native crop mIoU .22380/.19069 missed geographic floors. Held S1/S2 View .19610 vs scale-free spatial .20093. View saved 64.73% of private head bytes but only .0198% of deployment. Flood AM-01 NOT ESTABLISHED with held S1 native water IoU .03681. Same-size direct contrast loses to View on S2 but wins on S1. Linear exceeds View on both.

Downstream probes on frozen AnySat. Two crop tiles and four flood events, simulated coarsening, CPU. All support rules retained. No sensor-general or capacity claim. [Report](ma-1081-anysat-sensor-scale/RESULTS.md) · [Verification](ma-1081-anysat-sensor-scale/VERIFICATION.json)

### MA-1080 · FAIL · 2026-12-26

MA-1080 FAIL on ACG urban. Rotation had .16552/.17356 held L/S mIoU vs .17147/.18090 for free maps costing 21,600 B more. Exact two-list storage beats dynamic methods at 345,188,572 B. Chesapeake AM-01 FAIL for mixed readouts and both signs. Mixing still improves Sentinel mIoU by .08296 over private dispatch at equal exposures, but only .00613 over dispatch by band. Rotation minus free is +.00081/+.00035 on this second task.

Two optical instrument families with crossed band assignments. Nominal centers, anonymous scenes, coarse token outputs, CPU. Post-outcome diagnostic localizes L tree collapse to the native wavelength switch on Chesapeake. No unseen-instrument, new capacity or GPU claim. Two reports, 436 scores and 26 tests. [Report](ma-1080-dofa-sensor-wavelength/RESULTS.md) · [Verification](ma-1080-dofa-sensor-wavelength/VERIFICATION.json) · [Chesapeake](ma-1080-dofa-sensor-wavelength/chesapeake/RESULTS.md) · [DOFA comparison](evidence_map/dofa/README.md)

### MA-1079 · FAIL · 2026-12-26

MA-1079 FAIL with matched native readouts. On 942 additional EuroSAT images, orthogonal accuracy .70860/.77893 vs .80911/.78794 for an equally sized free map. Initial unmatched probe NOT ESTABLISHED. AM-04 ordinary rank 8 plus channelwise spatial means is PROMISING on 455 additional images, total 350,017,734 vs 444,775,254 B native, mean accuracies .84322/.86227 vs .84542/.86300. Orthogonal addition FAIL.

One Sentinel-2 dataset at 64 pixels. Nine observed categories in the matched and mean screens. No overall speedup on both lists or new sensor result. Five reports, 447 scored rows and 33 tests linked in the evidence map. [Report](ma-1079-dofa-wavelength-filter/matched/RESULTS.md) · [Verification](ma-1079-dofa-wavelength-filter/matched/VERIFICATION.json) · [AM-04](ma-1079-dofa-wavelength-filter/mean_filter/RESULTS.md) · [Interactive study](ma-1079-dofa-wavelength-filter/mean_filter/EXPLORER.html)

### MA-1066 · UNTESTED · 2026-12-26

MA-1066 AM-01 corrected the terminal bag offset and device placement. All 17 CPU tests passed, including upstream Python forward with stubbed kernels. No native CUDA measurement or new scientific claim. A fresh dataset and reviewed GPU runtime are needed. [Amendment](ma-1066-ttrec-role-mirror/AMENDMENT.md)

### MA-1076 · NOT ESTABLISHED · 2026-12-26

MA-1076 is NOT ESTABLISHED on GPU. On CPU, conversion of 1,024 hot rotations to vectors passes 6/6 on speed, fidelity and storage (76,457 to 109,399 B), but the joint view test fails 6/6 against TT8 or replacement. In a separate CPU repeat, suppressing redundant decoder rows yields ≥5% paired gains at batches 128–512 for DHE and rotation against full generation plus lookup.

204 primary and 42 additional files reproduced exactly. Static MovieLens 32M observations, no hardware counter or native TT-Rec evidence. A GPU inventory plan was prepared only. [Report](ma-1076-gpu-cache-materialization/RESULTS.md) · [Verification](ma-1076-gpu-cache-materialization/VERIFICATION.json)

### MA-1073 · FAIL · 2026-12-26

MA-1073 FAIL on ML-32M. Rotation AUC .618494/.607414 vs block .618901/.607583. TT4 outperforms both at fewer bytes. Folded deployment saves 21 B and reaches 1.26–1.56x the throughput of explicit rotations in a technical repeat. With gap-coded dictionaries, plain disjoint-rank sharing uses 13.8–15.4% fewer bytes than independent QR sum and meets the paired controls in all six blocks.

Two fields and two panels, one service. No capacity claim. Gap coding expands at load. Timing is implementation dependent. The rotation can be absorbed into a 2×2 bilinear readout in this architecture. Verified 228 original and 912 re-encoded files. [Report](ma-1073-field-codebook-mirror/RESULTS.md) · [Verification](ma-1073-field-codebook-mirror/VERIFICATION.json)

### Historical branch audit · 2026-12-26

[Evidence map](evidence_map/README.md) · [Search offline](evidence_map/MAP.html) · [Pinned files](evidence_map/PINS.csv) · [Rechecks](evidence_map/HISTORICAL_CHECKS.json)

The cumulative ledger now includes 29 previously separate branch decisions across 27 IDs. MA-350 is PROMISING only for an oracle rotation grid. MA-1141 is NOT ESTABLISHED because its teacher failed. The remaining 25 IDs have scoped FAILs. The interrupted GPT-2 experiment for MA-526 remains inconclusive, alongside a distinct failed Pythia screen. Both MA-533 and MA-534 have two separate protocols. Eighty-six tests passed. Numeric replay limits for MA-352, MA-1018 and MA-1120 are retained. No new fresh worlds were used in reconciliation.

### MA-1072 · FAIL · 2026-12-26

MA-1072 is a scoped FAIL on MovieLens 32M. The selected rotation costs 113,321 B and gets .586176/.583447 tail AUC vs .587937/.584695 for a 55,975 B bias. All 798 audit exports verified. Separate AM-03 confirms a simple known/unknown user fallback with .039404/.038622 lower BCE vs raw DHE at 6.37% extra bytes. No incremental rotation win in either follow-up panel.

Two user and time panels per evaluation, three initializations. The item prior has lower mean logloss than the fallback in both confirmation panels. No capacity, optimized TT-Rec or production claim. [Report](ma-1072-zipf-private-frontier/RESULTS.md) · [Verification](ma-1072-zipf-private-frontier/VERIFICATION.json)

### MA-1071 · FAIL · 2026-12-26

MA-1071 is a scoped FAIL on held-out restaurant region × facet cells. Mirror mean loss .649798 vs .650865 native, .669537 six pair gates and .646514 uniform. Payload 11,255 B vs 13,355 B for six pair gates and 9,896 B uniform. All 45 fits reproduce exactly.

Five initializations on one 292-interaction audit. Native task gates can absorb the first rotation. Geographic specialization remains uncertain, especially in the two small regions. [Report](ma-1071-mmoe-task-view/RESULTS.md) · [Verification](ma-1071-mmoe-task-view/VERIFICATION.json)

### MA-1070 · FAIL · 2026-12-26

MA-1070 is a scoped FAIL on KuaiRand-1K. Task rotations yield click/like AUC .759297/.866662 vs .759355/.867641 for paired gain and .759535/.869450 for rank one. At 190,104 B vs native 189,318 B, eager throughput is 27.8–36.3% of native. All 21 paid models replay exactly.

Three training seeds on one later period. Post hoc folding recovers 88.1–94.8% of native QPS with expanded weights. The private-state decomposition uses development dates only. No capacity or production claim. [Report](ma-1070-mmoe-task-view/RESULTS.md) · [Verification](ma-1070-mmoe-task-view/VERIFICATION.json)

## Historical queue snapshots

Earlier next-candidate labels below describe their original checkpoints. For the latest decision use the handoff above.

MA-1046 is a scoped FAIL: Chronos distribution View loses on fresh Weather and Australian Electricity; normalized-Hermite aliases it. MA-1047 is a scoped FAIL: TimesFM factorized domain×horizon affine MASE 2.2767/4.5948 vs native 2.2744/4.0873; H100 latency NOT ESTABLISHED. MA-1048 is a scoped FAIL: Moirai factorized frequency×sensor CRPS 13.994/85.062 vs zero-shot 4.074/4.039, with additive native calibration aliasing it. MA-1049 is NOT ESTABLISHED: pinned PEMS08 source lacks documented channel semantics. MA-1050 is a scoped FAIL: reduced CPU TimeMixer-like audit MSE .044012 Mirror vs .043438 hard share and .043244 additive. MA-1051 is a scoped FAIL: reduced CPU iTransformer-style PEMS07 audit MSE .212196 vs .212165 shared and .212180 FiLM. MA-1052 is a scoped FAIL: TRACE+Mirror MASE 1.063280 vs 1.063251 hard share and 1.061715 diagonal. MA-1053 is a scoped FAIL: MOMENT forecast MASE .920243 vs .917809 diagonal, ECG accuracy .831778 vs .850000 diagonal, anomaly point F1 .046243 vs .044901 diagonal but AUPRC .015390 vs .015931. MA-1055 is a scoped FAIL: N-BEATS phase MASE 2.264272 vs 2.275778 hard share, 2.281254 gain and 2.229177 common phase. MA-1056 is a scoped FAIL: DLinear+annual phase MASE .445625 vs .445626 DLinear, .445703 gain and .384308 last-value naive; phase adds 252 B and 2.53× latency. MA-1057 is a scoped FAIL: held Moirai 15m×1h CRPS 7.347/7.201 factorized vs 1.878/1.788 native and 1.733 seasonal naive; exact additive-log alias, corrected payload 55,321,654 B vs additive 55,321,641 B, including required normalization state. MA-1058 is a scoped FAIL: held Chronos cold-start Mirror uses 35,310 B adapter state vs 557,410 B independent LoRA, but only saves 1.53% full payload; audit MASE is 18.8–20.0% worse than independent LoRA and 0.31–0.47% worse than same-cost diagonal. Two sampling draws on one PEMS-BAY network; see the disclosed stochastic redraw limitation in its verification. MA-1054 remains P1. MA-1059 is a corrected scoped FAIL under AM-01: two sampling draws over 24 frozen tourism audit series give macro MASE 5.587546 Mirror vs 5.564286 native and 3.735720 seasonal naive; sparse residual worsens to 5.663872. Complete payload saves 2.33% vs independent LoRA. MA-1062 is a scoped FAIL: on MovieLens 100K, H=512 field Mirror logloss .605938 vs .606059 strongest diagonal and .607905 plain hash; AUC .716810 vs .765202 full DLRM; complete payload 50,595 B vs 187,591 B (73.0% less), but lookup p95 5.4–6.6× plain hash. Serialized replay passed; labels/IDs were not persisted. MA-1063 is a scoped FAIL on MovieLens 1M: full-table AUC .789620 at 1,282,540 B; shared DHE .777046 at 106,783 B; Mirror .776929 at 107,238 B; matched diagonal .777068 at 107,158 B. Mirror passes the 25% payload and 80% DHE-throughput gates, but fails the +.005 matched-control AUC gate and full-table AUC tolerance; replay is verified across 12 serialized models. See `ma-1063-dhe-id-view/RESULTS.md`. MA-1064 is a scoped FAIL on the new MovieLens 1M split: cutoff-5 Mirror+residual rare-item AUC beats ordinary residual by .0044/.0066 on two seeds, missing the +.005 gate once; throughput is 79.8%/81.5% of DHE, missing 80% once. Payload is 179,623 B vs 1,282,473 B full tables; overall logloss gate passes. The 99,718 MA-1063 audit pairs were excluded; no user rare slice was available. See `ma-1064-dhe-rare-id-fallback/RESULTS.md`. MA-1054 remains P1. MA-1065 is a scoped development-only FAIL: on MovieLens 1M binary GMF, independent QR, shared QR, and shared QR+Givens remained at AUC≈0.5 through 15 epochs; FiLM reached .76293/.76486 and full tables .80837/.80747. No fresh audit was opened; payload and throughput remain unmeasured. CTR and optimized QR-Rec remain untested. See `ma-1065-qr-complementary-mirror/STATUS.md`. MA-1066 remains **UNTESTED**: GPU Control has no public profile-provisioning operation and only its configured MAP-44M commit is executable; MA-1066 preview returned `TRAINING_PROFILE_UNAVAILABLE`. A GPU environment with optimized TTEmbeddingBag is required. See `ma-1066-ttrec-role-mirror/FEASIBILITY.md`. The upstream FBTT-Embedding source is pinned at `b95947c`. The registry next candidate remains MA-1066.

MA-1066 remains **UNTESTED**. A hash-locked GPU Control manifest and dependency lock are committed on its dedicated branch, but exact-commit inspection/preview return `TRAINING_EXPERIMENT_MANIFEST_INVALID`; no plan or job could be prepared. The local worker also has no CUDA. No model, audit, payload or QPS measurement ran. Reopen only after manifest acceptance and a reviewed optimized TTEmbeddingBag GPU profile are available. See `ma-1066-ttrec-role-mirror/FEASIBILITY.md`.

MA-1067 is **NOT ESTABLISHED**: MovieLens GMF is single-task and cannot test the registered field×task claim; the official Criteo multi-objective dataset is 1 TB (CC-BY-NC-SA 4.0). No training or audit ran. See `ma-1067-ttrec-field-task-view/STATUS.md` on its dedicated branch.

### MA-1059 result — 2026-11-26

**H:** Shared rank-2 Chronos output basis plus per-series angle should improve held-out Tourism MASE by at least 2% over native and pooled LoRA, beat same-cost diagonal by >0.1%, and need trend residuals on no more than 25% of series.

**T:** AM-01 corrected the hook leak and residual denominator error before audit. Pinned Chronos-T5-Tiny / Monash monthly Tourism, 40 fit / 16 dev / 24 sealed audit IDs, two sampling seeds, 12-month context/horizon. Controls: native, pooled LoRA, angle, diagonal, two direct gains, independent LoRA, sparse residual, persistence, seasonal naive.

**D:** FAIL. Two-seed macro MASE: Mirror 5.587546; native 5.564286; pooled 5.584619; diagonal 5.580430; seasonal naive 3.735720. Residual selection 3/24; Mirror+residual worsens to 5.663872. Mirror bundle 33,625,090 B vs 34,425,767 B independent (2.33% saving); method state is 35,366 B vs 836,043 B. Exact 432-forecast serialized replay and 432 metric rows pass; 6 tests pass.

**C:** Seasonal naive dominates, so the 12-month-context foundation model may be mismatched to this seasonal dataset. The angle also fails to beat diagonal at near-identical bytes.

**U:** One dataset family, two stochastic draws on the same audit series, CPU only. No independent data worlds, near-convergence, or capacity claim.

See `experiments/mirror_applications/ma-1059-time-series-view-geometry/RESULTS.md` and dedicated branch `research/ma-1059-temporal-view-geometry-20261125`. Next: P0 MA-1062.

### MA-1062 result — 2026-11-26

**H:** Shared H=512 field-salted embeddings plus eight 2D Givens angles per field should improve fresh logloss by ≥0.002 over shared hash/diagonal, stay within .005 AUC of full tables, save ≥25% complete bytes, and keep lookup p95 ≤1.25× plain hash.

**T:** Compact CPU DLRM on official GroupLens MovieLens 100K; rating≥4 preference label; `ua.base` 81,490 train / 9,080 dev; `ua.test` 9,430 audit; two fresh training seeds. Controls: full field tables, H=128/512 shared hash, four 128-row field tables, paired and per-channel diagonal, Mirror at H=128/512. AM-01/02 are disclosed in the report; the failed initial audit attempt did zero updates and generated no metrics.

**D:** FAIL. Mean audit logloss Mirror H=512 .605938, best diagonal .606059, shared hash .607905, full .571250. Mirror AUC .716810 vs full .765202, failing tolerance. Payload 50,595 B vs 187,591 B full (73.0% smaller), but lookup p95 is 5.4–6.6× plain hash. Eighteen serialized payload prediction replays differ by at most 2.4e-7 logits; metric difference ≤2.2e-11. Six tests pass.

**C:** Most storage gain comes from ordinary hashing. A per-coordinate diagonal essentially matches Mirror, while embedding collisions/limited epochs leave the shared table far below full DLRM quality.

**U:** One MovieLens split, two training seeds, CPU only; no production DLRM, GPU bandwidth, independent dataset or near-convergence evidence. No capacity claim.

See `experiments/mirror_applications/ma-1062-dlrm-field-view/RESULTS.md` and `VERIFICATION.json` on `research/ma-1062-dlrm-field-view-20261126`. Next: P0 MA-1063.

### MA-1052 result — 2026-11-25

**H:** A two-parameter-per-selected-module role code on pooled TRACE should improve audit MASE by ≥2% over both hard-shared TRACE and matched diagonal rank gain, within 5% of private specialists.

**T:** Pinned MOMENT-1-base, paper-derived TRACE Gated DSIC/ProjDown, ETTh1/ETTh2 OT at H=192/720; dev seed 105201, audit seed 105202; 84 rank-2 LoRA sites, 4 selected per role, 30 updates/role. Native TRACE specialists, pooled hard sharing, diagonal code, linear probe, seasonal naive controls.

**D:** FAIL, scoped to the registered Mirror gate. Canonical serialized-payload audit macro MASE: Mirror 1.063280, hard share 1.063251, diagonal 1.061715. Mirror payload 471,985,837 B including one base, 543 B over hard sharing.

**C:** The existing shared LoRA basis and ProjDown head already capture cross-role overlap; task/horizon rank rotation adds no measurable quality advantage over simple gates.

**U:** No near-convergence/capacity evidence, no GPU evidence, one fresh seed and two ETT datasets only. Pooled in-memory metrics differed from reloaded payload metrics; serialized-payload replay is exact and canonical, while the cause of that discrepancy remains unresolved.

See `experiments/mirror_applications/ma-1052-trace-selected-lora-mirror/RESULTS.md` and its dedicated branch `research/ma-1052-trace-selected-lora-mirror-20261125`. Next: P0 MA-1053.

### MA-1053 result — 2026-11-25

**H:** A task-conditioned rank-32 shared projection with eight pre-projection paired-plane angles should maintain MOMENT forecasting, anomaly reconstruction and ECG classification while using less adaptation state than independent projections; Mirror must beat hard sharing and matched diagonal codes on at least one task with all other native-quality tolerances retained.

**T:** Pinned MOMENT-1-base, official code commit 38f7310ad594100747ca2a8357e9c7ca7d323e0e; ETTm2 chronological holdout, ECG5000 official test, tiltAPB2 normal-prefix calibration and one-event suffix; development seed 105301, audit seed 105302. Frozen encoder; rank 32; eight angles per task (24 total scalar codes); 30 updates/task, batch 8. Controls: native MOMENT heads, hard share, equal-byte diagonal gains, independent rank-32 projections, seasonal naive and majority.

**D:** FAIL for the preregistered all-task gate. Forecast MASE: Mirror .920243 vs diagonal .917809; ECG accuracy .831778 vs diagonal .850000 and native .867556; anomaly F1 .046243 vs diagonal .044901 but AUPRC .015390 vs .015931. Mirror bundle 888,101 B, 161 B above hard share, 5 B above diagonal, 18.13% below independent adaptation state; complete payload difference vs independent only 0.043%.

**C:** The shared low-rank basis/diagonal control already explains the multi-task reuse. The small single-event F1 change trades off AUPRC and has low precision/recall, while classification misses native tolerance.

**U:** One seed and dataset per task; anomaly has one event; no near-convergence/capacity evidence or GPU latency. Native forecast/classification heads are small-budget fitted; only reconstruction was pretrained.

See `experiments/mirror_applications/ma-1053-moment-task-codes/RESULTS.md` and branch `research/ma-1053-moment-task-codes-20261125`. Next eligible P0: MA-1056 (PA336); MA-1054 remains P1.

### MA-1055 result — 2026-11-25

MA-1055 is a scoped fixed-budget FAIL on official pinned N-BEATS. Across two ETTm2 channel-holdout seeds, factorized phase MASE is 2.264272 vs 2.275778 hard share, 2.281254 matched gain and 2.229177 common phase; its 0.51% hard-share gain misses the 2% gate. Its serialized payload is 4,974,395 B vs 4,973,697 B hard share and 4,974,078 B flat phase. Twelve serialized checkpoint replays and hash/byte checks pass. A development runner initially emitted ETTm1 audit output; preserved and excluded from selection, with audit moved to ETTm2 non-OT channels under AM-01. No capacity claim. See `ma-1055-nbeats-mirror-coeff/RESULTS.md`.

### MA-1056 result — 2026-11-25

MA-1056 is a scoped FAIL on pinned official DLinear and the public daily Exchange-Rate panel. Two audit seeds: annual phase Mirror macro MASE 0.445625, effectively tied with DLinear 0.445626 and matched per-series gain 0.445703; tuned last-value naive is stronger at 0.384308. Phase payload is 197,721 B vs 197,469 B DLinear and inference latency averages 2.53× DLinear. Three tests and twelve serialized checkpoint replays pass. Fixed-update CPU screen; no capacity claim. See `ma-1056-dlinear-periodic-view/RESULTS.md`.

Previous: MA-1033 is complete as a scoped frozen CLIP ViT-B/32 class×domain composition FAIL: Mirror averages 86.25% held-out-cell accuracy vs 86.67% additive and shared across three fresh image seeds; it wins one seed and loses two against additive. Learned payload 1,580,814 B vs 1,744,542 B independent cells (9.39%, below the 25% gate); complete-bundle saving only 0.0268%. Exact serialization/data/metric replay and three tests pass. No official prompt-learning reproduction. See `experiments/mirror_applications/ma-1033-class-domain-prompt-mirror/RESULTS.md`.

Previous: MA-1031 is complete as a scoped synthetic SAM2.1 Hiera-tiny CPU FAIL: Mirror click history is 503 B vs 544 B direct (7.5% saving) and mean J&F 0.77332 vs 0.83345 direct. Native 8px-grid control uses only 318 B and scores 0.83840. Mirror uses the same 40 clicks/video; complete-session savings are 43 B. Four tests and input/history/prediction/metric replay pass. See `experiments/mirror_applications/ma-1031-sam2-interactive-prompt-view/RESULTS.md`.

Previous: MA-1030 is a scoped synthetic SAM2.1 Hiera-tiny CPU FAIL: one causal private slot cut object-memory state 50.0%, but selected non-rare ID42 in all 18 frame-world opportunities and never shifted ID99. J&F 0.17772 vs 0.60567 independent and 0.28987 rank-1 additive; full-session savings 0.240%, and rank-1 dominates. Input/payload/prediction hashes, metric replay and four tests pass. See `experiments/mirror_applications/ma-1030-sam2-rare-object-private-fallback/RESULTS.md`.

Previous: MA-1029 is a scoped synthetic SAM ViT-B adapter FAIL: Mirror uses 20,505 B adaptation state (64.0% below independent) but hard sharing is 188 B smaller at effectively equal quality; FiLM is higher quality in all three fresh worlds. Full-bundle savings versus independent are only 36,454 B. Six tests and saved metric/payload/data-hash verification pass. See `experiments/mirror_applications/ma-1029-mopeft-sam-expert-view/RESULTS.md`.

Previous: MA-1028 is NOT ESTABLISHED: official SAM2Long multi-object path scoring assumes scalar object scores, so the registered two-object tree control could not run. A one-object 12-frame diagnostic is exploratory only; masks tie exactly across controls and Mirror path memory shrinks 62.5%, but complete-session bytes only 3.11% (hard sharing is 240 B smaller). Six artifact/metric/source tests pass. See `experiments/mirror_applications/ma-1028-sam2long-memory-path-view/EXECUTION_BLOCKER.md`.

Previous: MA-1027 is complete as a scoped SAM2.1 Hiera-tiny synthetic CPU FAIL: two-angle Givens memory Mirror saves 23.84% object-state bytes but only 0.303% full-session bytes; J&F collapses to 0.03043 vs 0.87608 independent and 0.36879 rank-1 additive. Exact replay, payload hashes/arithmetic and six tests pass. One five-frame four-object generated clip; no natural-video/GPU claim. See `experiments/mirror_applications/ma-1027-sam2-object-state-view/README.md`.

Previous: MA-1026 is complete as a bounded CIFAR-10/CLIP MaPLe FAIL: paired-modality Mirror prompts use 3,161,136 B vs 12,641,981 B independent prompts (75.0% less) and match independent novel accuracy (85.94%), but score H=81.27%, 1.28 pp below both rank-1 additive and hard-shared MaPLe (82.55%). Held-out domain×class accuracy ties at 79.17%. Full bundle is 612,024,716 B. Exact replay, data/asset hashes and five tests pass. Reduced-depth CPU adaptation, not official MaPLe reproduction. Continue to P0 MA-1027. See `experiments/mirror_applications/ma-1026-maple-coupled-view/RESULTS.md`.

Previous: MA-1025 is complete as a bounded CIFAR-10/frozen CLIP FAIL: Mirror uses 74,935 B learned state and reaches 81.25% novel accuracy (13/16), 6.25 pp above the CoCoOp-style control, but ties rank-2 additive on all accuracies. Complete bundle is 608,938,515 B. Exact serialized replay, asset/data hashes and six tests pass. See `experiments/mirror_applications/ma-1025-cocoop-instance-view/RESULTS.md`.

Previous: MA-1024 is complete as a CIFAR-10/CLIP FAIL: Mirror prompt state saves 73.8% vs independent domain contexts, but novel accuracy is 77.34% vs 85.94% independent and 88.28% shared CoOp; H-mean misses the 1 pp tolerance. Full 608.9 MB bundle saves only 24,506 B, while shared CoOp is 73 B smaller. Native scalar Givens exactly aliases Mirror. Same-split replay, asset hashes and three tests pass; test split opened only after freeze. Continue to P0 MA-1025. See `experiments/mirror_applications/ma-1024-coop-prompt-mirror/RESULTS.md`.

MA-1017 is complete as a scoped synthetic FAIL for Mirror-specific attribution: four distinct task functions reach 98.44% shot accuracy with the Mirror schedule and ordinary scalar phase alike; both use 379 B and save 27.5% vs independent circuits, while no-view sharing reaches 51.56%. Five tests/replay pass; fresh sealed; no QPU/noisy-device claim. MA-1016/1017 are consecutive quantum-family failures with the same exact native scalar-phase alias, so pause MA-1018..1023 UNTESTED pending redesign. Continue to P0 MA-1024. See `experiments/mirror_applications/ma-1017-data-reupload-task-view/RESULTS.md` and `../../docs/phase2/QUANTUM_MIRROR_FAMILY_DIAGNOSTIC_2026-11-15.md`.

MA-1016 is complete as an aligned synthetic FAIL: four distinct TT-generated task functions have 100% exact teacher agreement; at 1,024 shots all methods score 95.31%. Mirror saves 3.4% actual bytes vs native rank-2 TT, below the 10% gate, exactly aliases a native scalar-phase control (567 B), and exceeds the independent angle bank by 48 B. Six tests/replay pass; fresh sealed; no QPU or official TensorHyper claim. Continue at P0 MA-1017. See `experiments/mirror_applications/ma-1016-tensorhyper-vqc-mirror/RESULTS.md`.

MA-1014 is complete as a bounded synthetic FAIL: post-DC feature Mirror violates acquired-line consistency (RMS .033-.083); exact final reprojection restores it but worsens heldout error by 8.6-14.7%. Pre-prior Mirror misses the 5% heldout-quality gate at all sites and adds 64 B. Exact replay and three tests pass; fresh sealed; no acquired MRI or clinical claim. Continue to P0 MA-1016 (MA-1015 is P1). See `experiments/mirror_applications/ma-1014-dc-commutation-audit/RESULTS.md`.

**Next eligible P0 in current registry after the completed MA-1013 screen: MA-1014**. MA-887 is complete as a scoped FAIL: same-model Pythia global RoPE position shift passed FP32 replay gates (max logit/NLL deltas .00903/.00285 nat) with an 82 B phase code, but this aliases known PA156 positional algebra and the unfused CPU path was slower in all three fresh buckets; Pythia70→Smol ridge missed +1 nat in all three. MA-886 is complete as a FAIL: a 138,560 B shared map+role-code payload (1.78% of full-ridge mapper bytes) missed native+1 nat in all six fresh target×seed rows; fanout latency beat two native prefill paths in 2/3 seeds, and adding its 166 MB producer checkpoint makes the system 25.8% larger than target-only native weights. MA-883 is complete as a FAIL: both Pythia→SmolLM2 pairs were development-hard; GELU residual missed native quality in 4/6 fresh conditions, lost to identity residual in all six, and used 108.9% of full-ridge bytes with 57.3% private state. MA-884/885 are P1; MA-889 is complete and the neural-scene lane advances below. MA-796 and MA-797 are consecutive scoped synthetic FAILs for Mirror attribution; MA-798/799 are paused per the [latent-dynamics task-View diagnostic](../../docs/phase2/LATENT_DYNAMICS_TASK_VIEW_DIAGNOSTIC_2026-11-11.md). MA-800 factorized coefficients cost 12.2% more bytes than independent; MA-801 task×state CP saves only 0.26%. Both recover synthetic heldout functions with active top-2 local inference but exactly alias native factorization controls. Pause this lane; see [Vector-Network coefficient diagnostic](../../docs/phase2/VECTOR_NETWORK_MIRROR_COEFFICIENT_DIAGNOSTIC_2026-11-11.md). Fresh remained sealed for both. MA-802 is a scoped synthetic Koopman FAIL: latent Views reach 1.06e-7 horizon-40 error with rho .536 and 26.9% byte savings versus independent operators, but add 1.67× active MAC and exactly alias native low-rank conditioning. MA-803 is a scoped synthetic FAIL: eigenmode Views reach horizon-48 nRMSE 1.01e-7 at rho .680 but save only 1.6% bytes vs dense; the native diagonal table is 28 B smaller at equal MACs and native spectral factorization aliases exactly. MA-802/803 direct regime-coordinate lane is paused; see [Koopman regime-view diagnostic](../../docs/phase2/KOOPMAN_REGIME_VIEW_FAMILY_DIAGNOSTIC_2026-11-11.md). MA-804 shows two private residuals restore exceptional-regime horizon quality, but saves only 14.3% bytes, costs 1.89× MAC and exactly aliases native shared/private controls. MA-805 is a scoped known-physics FAIL: diffusivity Views use 34.1% fewer bytes than independent FNO kernels with zero heldout error, but shared unconditioned KNO has .0071 error at fewer bytes and native physical-parameter conditioning aliases exactly. MA-806 and MA-807 are scoped synthetic robot-policy FAILs: both use additive Givens views that exactly alias native composition, add 18.75% MAC, and the MA-807 payload misses the 25% byte gate. Pause MA-806/807 and direct additive-angle MA-808 pending a Mirror-distinct action mechanism; see `docs/phase2/ROBOT_ACTION_GIVENS_VIEW_DIAGNOSTIC_2026-11-11.md`. MA-809 is a synthetic FAIL: shared rank-2/Givens Views use 886 B but miss OOD quality (nRMSE .0327; success .812); a private rank-1 correction restores quality but the 1,748 B total exceeds 1,075 B independent and matches native Givens+rank1 within 2 B. Fresh sealed. MA-810/811 both show synthetic low-rank/additive factor compression with exact ordinary-control aliases. MA-811 Mirror is 1,981 B vs 6,395 B independent, but native additive factorization uses 1,961 B at identical heldout sequence error and compute. Fresh sealed. MA-813 code-only extension is a synthetic FAIL: new skill code reaches nRMSE 2.87e-8 but full payload (1,440 B) exceeds fresh rank-2 LoRA (981 B) and independent matrix (754 B); native shared-basis code aliases. Fresh sealed. MA-816 is a synthetic FAIL: shared-only nRMSE .00947 passes tolerance at 723 B; exact what×how factorization costs 1,724 B and aliases native tensor factorization at 1,728 B. Fresh sealed. MA-817 new-what code is a scoped FAIL: nRMSE 9.99e-8, but full bytes 1,241 exceeds explicit operand 1,125 B; native coordinate code aliases. Fresh sealed. MA-818 is a synthetic FAIL: new how uses 1,603 B vs 2,088 B explicit (23.2%, below gate) and aliases native operator coordinates (1,611 B). Together MA-816/817/818 show no demonstrated advantage beyond shared/core or native coordinate factorization in these synthetic tasks. Fresh sealed. MA-819 is a synthetic FAIL for Mirror-specific value: native system embeddings exactly match role Views at 1,911 B/zero rollout error. The shared-only map is cheaper but slightly misses tolerance. Heldout-scored role codes were present in payload, so unseen-system generalization was not tested. MA-821 is a synthetic rank-adaptive FAIL for Mirror attribution: variable rank saves bytes and compute vs fixed width, but native per-task SVD truncation matches within 2 B. Fresh sealed. MA-822 is a scoped C16 toy FAIL: native cyclic indexing is 4 B smaller at identical output, while the independent tiny matrix table is smaller/faster at this size. Fresh sealed. MA-823 is a synthetic FAIL: Mirror graph code exactly matches native sparse routing metadata at 857 B; dense adjacency is 799 B. Scored topology codes are stored, so no topology generalization claim. MA-824 is a synthetic FAIL: topology×function composition matches native routing, and its 1,244 B full payload exceeds the 1,042 B independent pair payload. Heldout component IDs were stored. MA-826 is a scoped synthetic FAIL: Mirror edge Views exactly equal native GS-KAN affine transforms at 1,096 B; extra modulation only adds bytes. MA-827 source×target edge code is a synthetic FAIL: 1,708 B exact state exceeds native direct coefficients at 1,285 B; source-only code misses quality. Fresh sealed. MA-828 is a scoped FAIL for Mirror-specific attribution: native GS-KAN exactly matches its KAN expert Views; the dense control was untrained and cannot establish a MoE quality frontier. MA-829 is a scoped synthetic FAIL for Mirror-specific attribution: shared rational parents compress the adapter bank, but native shared coefficients exactly reproduce the function/evaluations. No KanAdapter speech-model result. MA-830 is a synthetic FAIL for Mirror-specific attribution: native task×layer factors are 20 B smaller with identical heldout outputs/evaluations. The independent pair table is 11,277 B at nRMSE .000545. Fresh sealed. MA-832 maps a synthetic private-function boundary: shared-only misses (.0386); four private rational bumps restore quality at 1,495 B vs 3,545 B independent. Native GS-KAN plus residual is 1,505 B with identical function/compute. Fresh sealed. MA-833 is a scoped synthetic FAIL: KARC-like Fourier readouts show a shared/private frontier, but native low-rank readouts match at 6,267 B and same errors/evaluations. Shared-only misses at .0355. No real KARC claim. MA-834 is a synthetic FAIL for Mirror specificity: support-selected basis Views produce 1,022 B and near-zero error, while native KARC family selection uses 1,020 B with the same outputs/features; fixed Fourier fails quality. Fresh sealed. Next eligible P0: MA-835. MA-835 is a scoped synthetic FAIL: rank-2 system codes and native readout factorization both use 1,469 B but miss rollout quality (nRMSE .03862); independent readouts meet quality at 2,690 B, while cubic basis growth restores near-zero error at 3,206 B. Fresh sealed; no trained KARC or unseen-system generalization claim. Next eligible P0: MA-836. MA-836 is a scoped synthetic FAIL: rank-2 Mirror/native NTK factorization aliases at 1,117 B but misses quality (nRMSE .09086); full-rank NTK-orthogonal basis is exact but uses 2,065 B vs 1,614 B independent and adds 9x forward MAC proxy without reducing functional overlap. Fresh sealed; no real PEFT or continual-learning claim. Next eligible P0: MA-837. MA-837 is a synthetic FAIL for Mirror-specific value: native no-task-storage feature generation and Mirror-generated coordinates exactly alias at 630 B, equal seen/unseen error and MACs; cached codes cost 936 B and add decode work. Fresh sealed. Next eligible P0: MA-838. MA-838 is a synthetic tanh-MLP FAIL: at delta .03 full tangent fit reaches .00248 nRMSE but the rank-4 shared basis has .04838; Mirror exactly aliases native PCA. At delta .20 tangent residual is .06658 and Mirror error 2.2189. It saves bytes vs independent deltas only by missing quality. Fresh sealed. Next eligible P0: MA-840. MA-840 is a scoped synthetic FAIL: at delta .03 shared rank0 reaches .01405 nRMSE at 3,091 B (33.9% fewer than independent), but rank4 is needed to improve to .00312 and costs 4,783 B vs 4,680 B; at delta .20 all tangent variants miss quality. Mirror exactly aliases native PCA/residual. Fresh sealed. Next eligible P0: MA-841. MA-841 is a synthetic causal-memory FAIL: rank3 passes reactivation/specificity/composition/necessity but uses 2,468 B vs 2,253 B independent and 6x decode MACs; lower ranks miss causal checks. Mirror aliases native Fisher-PCA. Fresh sealed. Next eligible P0: MA-842. MA-842 is a scoped synthetic composition FAIL: rank3 preserves 256 signed mixtures but saves only 9.2% bytes and costs 1.61x raw-add MACs; rank0 saves 29.9% but misses quality. Mirror aliases native PCA/addition. Fresh sealed. Next eligible P0: MA-843. MA-844 is a scoped synthetic information-geometry FAIL: Fisher codebook saves 69.7% bytes but nRMSE .04609 misses .02; Euclidean has the same error/retrieval, while Fisher assignment costs 2x distance MACs and aliases native Fisher k-means. Fresh sealed. Next eligible P0: MA-845. MA-845 is a scoped synthetic continual-memory FAIL: 16 codes plus 8 private fallbacks preserve retrieval at .00471 nRMSE but use 3,615 B, only 2.1% below independent and 11.3% below explicit SERAC/GRACE-style memory; native low-rank fallback aliases exactly. Fresh sealed. Next eligible P0: MA-846. MA-841/842 are consecutive scoped synthetic failures for linear/PCA engram-code attribution; pause MA-843 pending a Mirror-distinct reversible erase mechanism. See [engram family diagnostic](../../docs/phase2/ENGRAM_MIRROR_CODE_FAMILY_DIAGNOSTIC_2026-11-11.md). Continue with separate information-geometry candidate MA-844. MA-795 is a scoped synthetic FAIL: merge+rank1 lowers weighted test nRMSE to .02472 from merge-only 1.16 and saves 41.5% bytes vs independent, but misses the .02 gate, uses more bytes/active routing work than small two-expert controls, and exactly aliases native low-rank. Fresh remained sealed. See its dedicated branch report. MA-794 is a scoped synthetic FAIL: rank-2 depth×expert product codes save 75.1% bytes vs independent roles, but heldout nRMSE .0521 misses the .02 gate and payload/function exactly aliases native bilinear; fixed identity-router load is balanced by construction, fresh remained sealed. See its dedicated branch report. MA-756/757/758/760 and MA-773/776/777 remain UNTESTED pending Mirror-distinct hypotheses; see the family diagnostics in `docs/phase2/`. MA-775 is a scoped FAIL: rank-2 residual views use 970B vs 1,927B independent and invert successfully, but cost 2x MAC and exactly alias native rank-2 factorization. MA-780 is NOT ESTABLISHED: source screens MA-771/772/775 cannot support a pooled frontier because task banks and measurement conventions differ; OFT and trained INNSteer controls are absent. MA-781 is a synthetic FAIL: rank-2 bilinear layer×expert codes save 34.4% bytes vs independent and beat hard tying/additive embeddings on heldout error, but require 3.03× MAC and exactly alias native bilinear factorization. MA-783 is a synthetic FAIL: Givens layer views use 2,590B vs 5,158B independent and restore routed output quality, but add 33% MAC, take ~1.9× CPU time, and exactly alias native direct-angle Givens. MA-784 is a FAIL: K=1 plus four Givens role codes gives four logical orbit members but saves only 11.4% actual bytes vs independent K=4, misses the 25% gate, adds compute/latency, and exactly aliases native Givens. MA-785 is a scoped FAIL: aligned rank-2 expert residuals save 51.4% actual bytes vs independent, but native low-rank decompression aliases exactly; at σ=.05 the private rank needed for ≤.02 error exceeds independent bytes. Pause further UniPool direct-angle Givens-only variants; see `docs/phase2/UNIPOOL_GIVENS_MIRROR_DIAGNOSTIC_2026-11-09.md`.

MA-846 is NOT ESTABLISHED: frozen synthetic fresh seeds miss quality because target maps are not realizable by the implemented elementwise-modulated Hebbian update. Mirror/native low-rank alias at 1,777 B persistent + 4,608 B writable; no post-fresh tuning. Before claiming anything about differentiable plasticity, use an amended/new protocol with a realizable learner and new fresh seeds. Next eligible P0: MA-847 (persistent × transient Hebbian coordinates; PA229).

MA-574, MA-575, MA-576, MA-578, MA-581, MA-582, MA-589 and MA-591 are reconciled from their dedicated branches. MA-574 is NOT ESTABLISHED because its frozen source digest mismatches the committed source; the other seven are scoped FAILs. MA-581/582 triggered the documented MLA latent family pause for MA-583/585/586. MA-545 is reconciled as FAIL from its canonical few-shot routed FV branch; an alternative activation-only MA-545 protocol is preserved separately and also fails attribution, without pooling. MA-592 fails its top-2 prompt composition quality/native-L2P gates. MA-621 is a verified development FAIL: direct-angle exactly aliases Mirror and CAVIA fits the aligned tasks with fewer adaptation evaluations. MA-622 is a development FAIL: factorized rotations match direct-angle CAVIA exactly, so fresh seeds remained sealed. MA-622 is a development FAIL: aligned factorized context passed quality/state compression but exactly aliased native direct-angle CAVIA. MA-623 is a development FAIL: private residual rank restored held-out interactions only at payloads larger than independent CAVIA; native PCA residual exactly aliased Mirror. Fresh seeds stayed sealed for both. MA-624 is a development FAIL: direct CAVIA and generic pooled context matched Mirror held-out quality with fewer bytes and lower compute. Fresh remained sealed. MA-626 is a scoped FAIL for Mirror attribution: the canonical circle decoder achieved ~0.52% of dense-grid bytes, but direct native shape conditioning exactly aliased it and used fewer operations. Fresh stayed sealed. MA-627 is a scoped FAIL: compact periodic codes are 3.5% of independent sampled curves but exactly alias standard periodic activation modulation. Fresh stayed sealed. MA-628 is a scoped FAIL: 12-bit code reached mean nRMSE <0.0004 at ~4.1% of independent curve bytes, but the native COIN++ code exactly matched. Across MA-622–628, repeated exact aliases between Mirror and ordinary latent/conditioning methods trigger the documented implicit-function family pause. MA-625, MA-629 and MA-630 remain UNTESTED and paused pending a Mirror-specific proposal. MA-631 is a scoped FAIL: shared rank-2 edits were exact/local and reduced edit-state bytes, but the full payload missed its frozen gate and native additive factorization aliased Mirror. MA-632 is a scoped FAIL: private rank 0/2/4 was reconstructable but missed the full-payload gate; rank 8 exceeded independent storage, and rank 16 was underidentified. Joint low-rank matched quality at lower bytes. The repeated ROME/MEMIT shared-lowrank cause pauses MA-633/634 pending redesign (see `docs/phase2/ROME_EDIT_FAMILY_DIAGNOSTIC_2026-11-03.md`). MA-635 is a fixed-budget FAIL: the 2D code editor reduced bytes/compute versus full-output MEND but missed efficacy, and native low-rank MEND exactly aliased it. MA-636 is a scoped FAIL: rank-4 value coding preserved synthetic scope/efficacy but reduced complete SERAC memory by only 39%, and native PCA matched with lower measured latency. MA-637 is a scoped FAIL: sequential PCA value codes preserved synthetic retention and scope; full-payload savings grew from ~7% at 16 edits to ~38% at 128, but native PCA exactly aliased Mirror. This and MA-636 trigger a shared-value-code family pause for MA-638 pending redesign (see `docs/phase2/SERAC_GRACE_VALUE_CODE_DIAGNOSTIC_2026-11-03.md`). MA-639 is a scoped FAIL: null-space projection reduced leakage from 0.40 to 0; aligned rank-2 codes saved ~14.5% full bytes, below the gate, and native PCA exactly aliased. Fresh stayed sealed. MA-640 is a scoped FAIL: rank-1 role sharing did not beat independent bytes and aliased native gating; rank-2 exactly matched native low-rank. Fresh stayed sealed. MA-641 is a scoped FAIL: rank-4 codes compressed highly aligned 64/128 episode banks, but exactly aliased native PCA; private variation degraded recall and added decode compute. Fresh stayed sealed. MA-643 is a scoped FAIL: shared projector codes reduced complete resume bytes by ~6–8% at K<=4, but one K4 seed missed the quality ratio and native projector IDs exactly matched. K8 missed the byte gate; fresh stayed sealed. MA-646 is a scoped FAIL: static rank-4 basis capped cumulative rank; a dictionary view restored rank16 but matched ordinary block IDs, equaled ReLoRA restart bytes, and was larger than merged ReLoRA inference. Fresh stayed sealed. MA-647 is a scoped FAIL: a shared butterfly angle schedule retained rank16 and saved 7.6% vs independent ReLoRA, but native shared-angle BOFT exactly matched its state and function. Together MA-646/647 pause the ReLoRA restart-coordinate lane pending a proposal that beats native block-ID/BOFT controls (see `docs/phase2/RELORA_MIRROR_RESTART_FAMILY_DIAGNOSTIC_2026-11-04.md`). MA-649 is a scoped FAIL: rank4 Meta-SGD codes approached independent quality only on aligned tasks but saved ~4% full bytes vs a 25% gate; quality degraded with heterogeneity and native PCA matched. Fresh stayed sealed. MA-651 is a scoped FAIL: shared rank4 TTT state used ~42% of full state with good aligned quality, but private rank4 state was smaller and native IDs exactly matched; fixed basis lost ~9–10x tail MSE. Fresh stayed sealed. MA-652 is a scoped FAIL: private residual ranks 2/4 restored quality at 34%/46% of full TTT state; rank8 cost 69%. Shared/private results exactly matched native dictionary IDs. Together MA-651/652 pause the TTT shared-basis mode-ID lane pending a Mirror-distinct design (see `docs/phase2/TTT_MIRROR_WRITABLE_STATE_DIAGNOSTIC_2026-11-04.md`). MA-653 is a scoped FAIL: rank4 aligned values fit at 43% complete bytes, private rank2/4 restored quality at 55%/62%, and rank8 cost 76%; native low-rank memory exactly matched. Fresh stayed sealed. MA-655 is a fresh-verified scoped FAIL: rank4 program codes fit 16/64 aligned linear programs at 16.66/17.47KB vs 61.54/244.48KB independent, but exactly alias native PCA and lose bytes to explicit NSPM. MA-658 is a development FAIL: consolidation retained aligned tasks at 16.84KB vs 122.58KB independent, but exactly aliased native PCA; fresh stayed sealed. Across MA-653/655/658 the direct shared-basis memory/code mechanism repeatedly reproduces ordinary low-rank/PCA controls. Pause further variants whose sole proposal is storing memory programs as shared-basis IDs/codes until they identify a native-distinct mechanism; temporal retention, retrieval, or allocation proposals remain separately testable. See `docs/phase2/TEST_TIME_MEMORY_SHARED_BASIS_DIAGNOSTIC_2026-11-04.md`. MA-660 is operationally paused: its current compact online context is the previously tested CAVIA coordinate and overlaps writable TTT state; it needs a native-distinct proposal before execution (see CAVIA/TTT diagnostics). MA-661 is a development FAIL: rank4 input-basis SSM output is exact on aligned tasks and generator MACs fall by 33%, but actual bytes fall only 3.6% and native joint-basis projections exactly match; rank8 on residual tasks costs more bytes/compute than full. MA-663 is a development FAIL: rank4 CP used 19%/45% of full bytes for 64/16 aligned recurrence tables, and private rank2 reached NRMSE .018 at 72.5% bytes for a 64-task residual world; Mirror exactly aliased native CP. Fresh stayed sealed. Together these two SSM table-factorization failures pause MA-664 pending a native-distinct transition mechanism. MA-665 is a scoped FAIL: for aligned filters, rank8 Mirror/PCA used 58%/19% of independent bytes at N=16/64 but exactly aliased native PCA; a fixed DCT code had the same quality at 9%/7%. Fresh stayed sealed. MA-669 is a scoped FAIL: at N=64 an aligned 2D LoRA code reduced state/search cost relative to LoRAHub, but native low-rank coefficient codes exactly matched it; at N=16 the relative byte gate failed. The initial coordinate-search and intermediate Powell settings are preserved. MA-670 is a scoped FAIL: for 64 aligned source adapters and 16 mixtures, the shared bank used 5.7KB vs 53.6KB LoRAHub with exact quality; however native VeRA controls were 44B smaller and exact, while private residuals consumed most of the savings. Fresh stayed sealed. MA-671 is a scoped development FAIL: rho=0 shared codes used ~38% of full-bank bytes and ~59% of active MAC proxy. Native shared-basis MoLE exactly matched Mirror; the 2B serialization delta is key-name overhead. Nonzero shared-only residual errors were ~.02/.09; rank-2 private residual restored exact measured outputs at extra state/compute. Fresh stayed sealed. MA-672 is a scoped FAIL for Mirror-specific value: corrected rank-factorized full LoRA control yields ~21.9KB and 2.88M MAC proxy at rho=0; precomposition is exact at ~8KB/950k. Rank-2 private residual at rho=.05 slightly reduces error but doubles state/compute. Native coefficient control exactly matches function/compute; its 14B difference is key-name overhead. Initial flawed runs are preserved; serialized payload replay passed; fresh sealed. MA-673 is a scoped FAIL: corrected rank-1 LoRA task/layer factors reconstruct held-out separable outputs exactly at ~5.47KB versus ~6.12KB independent (90%, missing the 60% gate); native outer product matches exactly and is 6B smaller. Initial dense implementation preserved; serialized payload replay passed; fresh sealed. MA-674 is a scoped FAIL: corrected selected-atom execution shows top-2/4/8 errors .46–.48/.35–.39/.19–.22; top-16 is exact at lower bytes/MAC proxy but exactly aliases native sparse low-rank execution. The native payload is 2B larger only from field names. Initial all-atoms execution preserved; payload replay passed. MA-671..674 repeatedly reduce the LoRA composition result to ordinary shared low-rank coefficients/factors; MA-676/677 are operationally paused pending a distinct mechanism. MA-679 is a scoped FAIL for Mirror specificity: role-code embeddings used ~8.3KB vs ~15.4KB independent with exact held-out embeddings and zero measured cross-stream leakage, but native rank-1 role-conditioned embedding controls exactly match function/compute and the 16B serialization delta is key-name overhead. Fresh sealed. MA-680 is a scoped FAIL for Mirror specificity: rank-1 stream QKV views used ~6.6KB vs ~11.8KB independent and passed exact quality/causality, but native shared-basis coefficients exactly matched function/compute. Fresh sealed. MA-679/680 repeat the same native stream-role factorization alias, so MA-681/682 remain UNTESTED and operationally paused pending a distinct causal/parallel mechanism. MA-685 is paused as a duplicate of MA-640. MA-686 is a scoped FAIL: product-key retrieval used ~8.5KB/~491k MAC proxy versus flat ~34.3KB/3.15M and had zero false scope on exact keys; at noise .25 recall fell to .65–.71 and wrong-scope/absent activations exceeded 1%. Native low-rank product-key exactly matched Mirror values. Fresh sealed. MA-688 is a scoped FAIL for Mirror-specific attribution but maps a private allocation frontier: q0 suffices at rho0, q2 at rho=.05, q4 at rho=.2 to retain held-out quality and <6e-8 protected leakage; decode-inclusive compute exceeds full updates and native PCA+private exactly matches. Fresh sealed. MA-689 is a scoped FAIL: rank-4 episode codes survive deletion at rho=0 in 1,797B (~47% of independent bytes), but rho=.05/.2 miss the .02 recall gate; lookup adds 128 MAC/vector. Native PCA exactly matches function, compute and canonical bytes; fresh stayed sealed. The checkpoint retains one coordinate per episode, so this is storage relocation rather than semantic weight consolidation. MA-690 is a scoped FAIL: the local operator bank produced 64/2,520 quality/byte/compute-gated points, all at alpha=0; shared family+residual beat same-byte residual-only SVD on 587 points. All native family coordinates exactly matched Mirror; Givens/BOFT were tangent-only; fresh stayed sealed. MA-692 is a scoped synthetic FAIL: plane rotations commute with RoPE and match materialized attention within 2.05e-7 on three audit seeds; cross-plane transforms err by .194-.258. The serialized shared cache is 29.96% of independent payload, missing its 25% gate, and native phase coordinates exactly alias Mirror. No language/GPU claim. MA-693 is a scoped synthetic FAIL: deferred cross-plane Views matched explicit RoPE caches within 1.74e-7, while query-only approximation erred by .189-.264. Shared payload was 42.62% of independent, above the 25% gate; native Givens exactly aliases Mirror and transform break-even is one decode token. No language/GPU claim. MA-694 is a scoped synthetic FAIL: rho0/q0 shared MLA latent and rank-2 basis reconstructed exactly at 69.1% independent bytes, but rho=.1 required q8 for exactness at 137.5% bytes. Native shared-basis/PCA exactly aliases all Mirror outputs and payload hashes. No trained MLA/language/GPU claim. MA-695 is a scoped synthetic FAIL: one global cache supported four layer reads at 8.83% independent bytes/0.293x compute when aligned; rho=.1 required private q4 (13.1% bytes) for exact output. Native shared-basis controls exactly alias Mirror; corrected scaling run and initial invalid attempt are both preserved. No trained YOCO/language/GPU claim. MA-697 is a scoped synthetic FAIL for Mirror-specific value: lazy prefix-active specialist switching matches materialized caches within 2.34e-7 at 14.44% bytes; direct reuse/aLoRA prefix semantics err .598-.679. Native rotations exactly alias. Transform break-even is 128 tokens. No trained-model or serving claim. MA-699 is a scoped synthetic FAIL for Mirror-specific value: top-k lazy views match independent outputs within 1.86e-7, k8 uses 16.06% of cache bytes but 8.25x one-attention compute; native phase coordinates exactly alias. Output diversity is not an independent-capacity result. MA-701 is a scoped synthetic FAIL for Mirror-specific value: Householder views exactly reproduce generated task maps at 14.3% bytes (r1), 19.0% (r4), and 25.2% (r8), with 1.03–1.25x compute. Native Householder aliases exactly; corrected block-OFT control at similar bytes misses output. Initial dense-zero block payload is preserved. MA-702 is a scoped synthetic FAIL: Householder logical experts match independent FFNs at 9.0% bytes and 1.016x compute for r1; native Householder exactly aliases. Together MA-701/702 trigger the Householder reflection-code family pause: MA-703 remains UNTESTED pending a native-distinct factorized mechanism. See `docs/phase2/HOUSEHOLDER_MIRROR_FAMILY_DIAGNOSTIC_2026-11-09.md`. MA-704 is a scoped synthetic FAIL for Mirror specificity/runtime: two-stage GSOFT factors match dense maps within 2.7e-8 at 37.8% bytes and 1.25x MAC proxy, but native GSOFT exactly aliases and NumPy matrix-free runtime is ~28x slower than dense apply. No fused/GPU claim. MA-705 is a scoped synthetic FAIL: GSOFT experts use 12.7% bytes at one stage and match independent outputs; IA3/rank-one miss quality, native GSOFT exactly aliases, and NumPy runtime regresses. Together MA-704/705 pause MA-706 pending a native-distinct GSOFT mechanism. See `docs/phase2/GSOFT_MIRROR_FAMILY_DIAGNOSTIC_2026-11-09.md`. MA-707 is a scoped synthetic FAIL: stable exact recurrence at spectral radius .95000011; rank1 state is 28.1% independent, but Cayley solve/composition adds 43.2% compute and native Cayley exactly aliases. Initial invalid stability/replay metrics are preserved and corrected fixed-seed replay is documented. MA-708 is a scoped synthetic FAIL: ranks1/2/4 use 13.08%/25.58%/50.58% of independent bytes and <=1.063x MAC proxy; rank8 crosses to 100.57%. Exact native LDR coefficient alias; no trained-task/GPU claim. MA-709 is a scoped synthetic FAIL: aligned shared shift/gain Toeplitz views use 1,348B vs 4,614B independent Toeplitz and 262,662B dense, but native circular-convolution codes exactly alias; 5% private-kernel variation already raises NRMSE to .049-.053. Initial per-task serialization attempt is preserved; corrected same-seed model-payload audit is disclosed. No trained-task/GPU claim. MA-710 is a development FAIL with no valid audit for the amended method; its initial invalid fixed-bank attempt exposed audit IDs 71011-13: best alpha=.1 post-fit pruning retains 28/32 atoms but NRMSE=.141 at 8,376B, worse than equal-byte random prune (.023) and larger than independent Toeplitz (6,574B); native sparse coding aliases exactly. The initial fixed-bank implementation and audit artifacts are preserved but excluded; those IDs are contaminated. MA-711 is a development FAIL, audit unopened: rank1 PCA after DARE saves 14.3% bytes (misses 25% gate) while reducing synthetic task NRMSE from 2.878 to 1.370; native PCA exactly aliases. Higher PCA ranks exceed DARE bytes. Task Arithmetic/TIES are shared-merge interference references, not per-task capacity. MA-712 is a development FAIL with audit unopened: at N=8, DARE+PS saves ~4% bytes but NRMSE rises 2.81→8.69; at N=32 bytes fall 24,508B→9,797B while NRMSE rises 2.92→17.60. DARE did not prevent unbinding interference; Hadamard Mirror exactly aliases native PS. MA-713 is a development FAIL, audit unopened: magnitude top-k improves over random DARE at equal bytes (.754 vs 3.023 NRMSE), but rank1 PCA saves only 15.5% and degrades NRMSE to .905; native PCA exactly aliases. No full DELLA or natural-task claim. MA-714 is a development FAIL, audit unopened: projected Fisher codes save 43.4% bytes but loss is 1.265x full Fisher and <1% better than unweighted codes; native projected solve exactly aliases. Next P0 is MA-715, RegMean statistics to Mirror merge coefficients (PA177; PA26). See `docs/phase2/SSM_SHARED_FACTOR_MIRROR_DIAGNOSTIC_2026-11-04.md`. See `docs/phase2/CAVIA_IMPLICIT_FUNCTION_FAMILY_DIAGNOSTIC_2026-11-03.md`.

## Historical experiment handoffs

MA-883 is complete as a scoped FAIL on its dedicated branch `research/ma-883-sparse-nonlinear-repair-20261112`; MA-886 and MA-887 are complete; the next eligible P0 is MA-889.


MA-640 is complete as a scoped development FAIL on its dedicated research branch. MA-641 is complete as a scoped development FAIL. MA-643 is complete as a scoped development FAIL. MA-646 is complete as a scoped development FAIL. MA-647 is complete as a scoped development FAIL; the ReLoRA restart-coordinate lane is paused pending a Mirror-distinct design. MA-649 is complete as a scoped development FAIL. MA-651 is complete as a scoped development FAIL. MA-652 is complete as a scoped development FAIL; the TTT shared-basis mode-ID lane is paused. MA-653, MA-655 and MA-658 are complete scoped FAILs; MA-655 includes three fresh seeds, while MA-658 was stopped at development after exact native alias. The direct shared-basis memory/program-code family is paused pending native-distinct design. MA-660 is operationally paused pending a CAVIA/TTT-distinct hypothesis. MA-661 is complete as a development FAIL with fresh sealed. MA-663 and MA-665 are complete development FAILs with fresh sealed. MA-664 is operationally paused pending a native-distinct design. MA-689, MA-690, MA-692, MA-693, MA-694, MA-695, MA-697, MA-699, MA-701, MA-702, MA-704, MA-705, MA-707, MA-708, and MA-709 are complete scoped FAILs on dedicated research branches; MA-703 and MA-706 are operationally paused and MA-708 and MA-709 complete; MA-710 is a development FAIL with contaminated audit IDs for the amended method. MA-711 through MA-714 are development FAILs with audit unopened. MA-719 is a scoped FAIL: rho0 shared-only misses the byte gate (21% savings); rho>=.05 needs >50% private residual, with k=256 NRMSE .185/.252/.261 and complete bytes above dense. Magnitude selection beats random but does not meet gates; synthetic unstructured residuals only. MA-715 is a development FAIL: complete bundle including per-task Gram/cross statistics is 673,471B for Mirror/native projected RegMean vs 610,012B full RegMean; mean weight NRMSE .514 and exact native alias. Audit unopened. MA-715 is complete on its dedicated branch. MA-716 is a scoped synthetic FAIL: best held-out NRMSE .290 independent rank-8 LoRA and .313 aligned dense core; Mirror/native sparse top-2 NRMSE 1.070 and exact alias. Gauge refactorization prediction delta <=3.4e-16. The simplified pooled-SVD alignment did not reproduce full KnOTS; no natural adapter data or audit tasks were used. Next eligible P0 outside the paused relation-code family is MA-752. MA-732 amendment01 fits Green/boundary bases from training combinations and recovers heldout Poisson solutions at ~1e-14 with 55–64% fewer bytes than independent banks; native conditioning exactly aliases Mirror. Known linear PDE only, initial analytic-only implementation excluded. MA-731 diffusion operator codes meet relative solution error but exceed independent and native polynomial bytes and exactly alias native PCA. Synthetic linear diffusion only; audit unopened. MA-729 is a synthetic FAIL: adaptive width lowers active views to 1.06–1.28 but selective risk .219–.233 vs fixed-4 .094, and serialized state exceeds independent members. Disagreement equals confidence-only; audit unopened. MA-725 amendment 01 corrected batch size and replicated 3/3 fresh: Givens views reduce bytes 56.1% vs packed, with lower MSE than FiLM and 4.9% lower bytes; CPU inference is 1.90x slower than FiLM. Aligned synthetic only, not adopted. MA-724 code-space Laplace preserved synthetic fixed-feature metrics at 1,920B vs 12,924B full, but exactly aliases native subspace Laplace; a smaller rank-1 factor matched its metrics. Audit unopened; no neural claim. MA-722 is a synthetic posterior-basis FAIL for Mirror attribution: native q4 SVD is 2,792B, preserves NLL/coverage and saves 46.6% vs full SWAG basis, but Mirror exactly aliases. No neural posterior claim. MA-721 is a synthetic linear-regression FAIL: rank-8 SWAG/Mirror exact alias at 3,293B; rank-16 narrowly misses the NLL tolerance, rank-1 BNN is smaller. No neural posterior claim. MA-718 is a scoped synthetic FAIL: rank-6 native PCA preserved held-out deltas/compositions at NRMSE .0098 using 20,379B (62.2% below dense), but Mirror exactly aliases native PCA and has 6x dense projection-work proxy. Simplified DARE/DELLA controls and omitted TIES/Task Arithmetic rows are disclosed; audit unopened. MA-719 is a scoped FAIL: rho0 shared-only misses the byte gate (21% savings); rho>=.05 needs >50% private residual, with k=256 NRMSE .185/.252/.261 and complete bytes above dense. Magnitude selection beats random but does not meet gates; synthetic unstructured residuals only. The cumulative evidence branch is `research/ma-evidence-reconciliation-1155-20261009`; main remains untouched.

MA-733 is complete as a scoped synthetic FAIL: the four-band bank used 2,382–2,383B versus 4,123–4,137B independent spectra and met both error limits through rho=.05, but native shared-band and Mirror payload/functions alias exactly in all 54 paired settings; rho=.2 failed high-band quality. No trained FNO/PDE claim. Dedicated branch: `research/ma-733-fourier-mode-view-bank-20261109`.

MA-734 is complete as a scoped synthetic FAIL: rank-4 branch/trunk Views reached factor/operator nRMSE 2.60e-8/5.23e-8 at 1,552B, exactly aliasing native direct Givens and exceeding the compressed untied payload (1,358B). Hard tying and output FiLM failed quality. No trained DeepONet/PDE claim. Dedicated branch: `research/ma-734-deeponet-role-sharing-20261109`.

MA-736 is complete as a scoped analytic variable-diffusion FAIL: rank-4 shared PCA saves 29% but misses heldout interface quality; k=8 private residual reaches .01882/.01879 global/interface error but saves only 20.7%. Mirror aliases native PCA/private controls exactly. No trained FNO/DeepONet/PDE claim. Dedicated branch: `research/ma-736-shared-private-operator-20261109`.

MA-738 is complete as a scoped synthetic FAIL: independent expert NPZ is 1,626B; rank-4 shared View is 1,976B with near-zero quality and exact native PCA alias. Top-2 doubles active multiplications and yields high-band nRMSE .170. Oracle router/codes; no trained FNO/PDE. Dedicated branch: `research/ma-738-moe-neural-operator-view-bank-20261109`.

MA-740 is complete as a scoped analytic FAIL: phase-only adaptation misses n=4 quality; at n=8/16 it reaches .0143/.00443 but full-payload savings are 4–5%, task-state ratio .73, adaptation costs 7.7–15.4x CAVIA evaluations and native phase control aliases exactly. Fresh seeds sealed. No neural/PDE claim. Dedicated branch: `research/ma-740-few-observation-operator-adaptation-20261109`.

MA-741 is complete as a scoped synthetic FAIL: rank-2 relation codes preserve exact heldout quality at 9,028B vs 9,074B free R-GCN coefficients (only .5% savings) and exactly alias native rank-2 factorization. No trained R-GCN/real KG claim. Dedicated branch: `research/ma-741-rgcn-relation-views-20261109`.

MA-742 is complete as a scoped synthetic FAIL: learned relation-attribute codes recover held-out combinations at nRMSE 8e-8 / Hits@1 1.0, but exactly alias the native attribute generator and save only .8% vs free R-GCN coefficients. Along with MA-741, this triggers a pause of the relation-code factorization family; MA-743/744/746/749 remain UNTESTED pending a distinct design. No real KG claim. Dedicated branch: `research/ma-742-relation-attribute-coefficients-20261109`.

MA-751 is complete as a scoped synthetic FAIL: Givens Views preserve spatial output exactly but use 1,692B vs 1,617B copied and 23% more MACs; exact native Givens alias. No pretrained ControlNet/image quality claim. Dedicated branch: `research/ma-751-controlnet-branch-view-20261109`.

MA-752 is complete as a scoped synthetic FAIL: factorized condition×depth state recovers the designed heldout operators at 6,989B vs 8,962B independent (22.0% savings, below 25% gate) and exactly aliases native factorization. No trained ControlNet/T2I-Adapter or image-quality claim. Dedicated branch: `research/ma-752-controlnet-depth-views-20261109`.

MA-753 is complete as a scoped synthetic FAIL: shared rank-2 adapter basis preserves heldout and pair composition (nRMSE <1.1e-7) at 2,006B vs 8,811B full adapters (77.2% savings) but doubles MAC proxy and exactly aliases native PCA. No trained T2I-Adapter or image-generation claim. Dedicated branch: `research/ma-753-t2i-adapter-shared-basis-20261109`.

MA-755 is complete as a scoped synthetic FAIL: learned source×backbone two-tower bridges predict heldout pairs at nRMSE 4.91e-5 using 1,308B / 96 MAC vs independent 3,341B / 192 MAC; 2,500 updates; exact native two-tower alias. No pretrained model/image claim. Dedicated branch: `research/ma-755-ctrl-adapter-cross-backbone-20261109`.

MA-761 is complete as a scoped synthetic FAIL: one coordinate-conditioned local rule reaches 100% across five heldout goal cells at 5,631B vs 118,319B for an independent seen-goal bank with no unseen coverage; exact native coordinate-conditioning alias. No NCA growth/regeneration claim. Dedicated branch: `research/ma-761-goal-nca-mirror-code-20261109`.

MA-762 is complete as a scoped synthetic FAIL: rank-3 shared-rule Views achieve rollout nRMSE 2.98e-7 at 1,960B vs 3,786B independent (48.2% savings) but use 3× MACs; exact native kernel-factorization alias. No trained NCA/emergence claim. Dedicated branch: `research/ma-762-nca-rule-basis-views-20261109`.

MA-764 is complete as a scoped synthetic FAIL: attention-generated dynamic kernels achieve heldout rollout nRMSE 2.34e-7 at 1,037B vs 1,576B independent, but cost 2× MACs; native hypernetwork exactly aliases Mirror and feature-attention reaches .00465 error at equal bytes/compute. No trained NCA/emergence claim. Dedicated branch: `research/ma-764-attention-nca-rule-view-20261109`.

MA-765 is complete as a scoped synthetic FAIL: four-value pattern codes recover 96.7% of 30% damage at 1,013B vs 59,064B dense targets, with only 4.2% more operations; exact native analytic-generator alias. No learned NCA/emergence claim. Dedicated branch: `research/ma-765-morphology-code-bank-20261109`.

MA-767 is complete as a scoped synthetic FAIL: four-example rank-2 code adaptation reaches relative RMSE 1.3e-7 at 1,142B vs 1,427B full weights and 2,688 vs 81,920 adaptation ops; misses the 25% byte gate and exactly aliases native low-rank adapters. No real online/NCA claim. Dedicated branch: `research/ma-767-online-adaptation-code-space-20261109`.

MA-770 is **NOT ESTABLISHED** as a selected cross-domain meta-analysis: 16 reports show domain-specific compression points, but quality and compute metrics are incommensurate; no pooled score or universality claim is made. Per-domain rows are in `experiments/mirror_applications/ma-770-cross-domain-frontier-map/FRONTIER_MAP.csv`.

MA-771 is complete as a scoped synthetic FAIL: conditional RealNVP has heldout nRMSE 0 and cycle error 4.8e-7 but uses 701B vs 573B independent; exact native conditional-flow alias. Equal-size MLP/linear controls have ~.29 error. No trained flow/density claim. Dedicated branch: `research/ma-771-realnvp-functional-view-20261109`.

MA-772 is complete as a scoped synthetic FAIL: product condition×behavior factors reach heldout nRMSE 6.08e-9 and cycle error 4.8e-7, but use 1,071B vs 715B direct pair codes; exact native factorization alias. No trained conditional-flow claim. MA-771/772 trigger a pause of the invertible coupling coordinate-factorization lane pending a Mirror-distinct mechanism. Dedicated branch: `research/ma-772-condition-behavior-flow-code-20261109`.

## Verified status index

- **FAIL (686):** MA-009, MA-010, MA-011, MA-013, MA-017, MA-018, MA-019, MA-020, MA-024, MA-025, MA-028, MA-038, MA-048, MA-049, MA-053, MA-058, MA-061, MA-062, MA-063, MA-064, MA-065, MA-066, MA-067, MA-068, MA-069, MA-070, MA-071, MA-081, MA-084, MA-086, MA-088, MA-094, MA-096, MA-101, MA-102, MA-109, MA-112, MA-113, MA-114, MA-116, MA-119, MA-120, MA-123, MA-128, MA-129, MA-137, MA-148, MA-149, MA-154, MA-164, MA-170, MA-180, MA-184, MA-186, MA-188, MA-197, MA-199, MA-201, MA-203, MA-204, MA-205, MA-208, MA-210, MA-211, MA-212, MA-213, MA-214, MA-215, MA-219, MA-220, MA-231, MA-235, MA-242, MA-247, MA-248, MA-253, MA-254, MA-256, MA-257, MA-259, MA-260, MA-261, MA-262, MA-263, MA-264, MA-265, MA-266, MA-269, MA-271, MA-272, MA-273, MA-274, MA-275, MA-278, MA-279, MA-281, MA-283, MA-284, MA-286, MA-288, MA-289, MA-290, MA-292, MA-294, MA-296, MA-297, MA-298, MA-299, MA-301, MA-302, MA-303, MA-304, MA-305, MA-306, MA-307, MA-308, MA-309, MA-310, MA-311, MA-315, MA-317, MA-318, MA-319, MA-320, MA-322, MA-324, MA-327, MA-329, MA-331, MA-332, MA-333, MA-335, MA-337, MA-338, MA-341, MA-342, MA-347, MA-349, MA-351, MA-352, MA-353, MA-355, MA-356, MA-357, MA-358, MA-359, MA-360, MA-361, MA-362, MA-364, MA-366, MA-367, MA-368, MA-369, MA-370, MA-371, MA-372, MA-374, MA-375, MA-376, MA-377, MA-378, MA-379, MA-383, MA-385, MA-387, MA-389, MA-391, MA-392, MA-393, MA-395, MA-397, MA-399, MA-401, MA-403, MA-405, MA-407, MA-413, MA-416, MA-417, MA-418, MA-419, MA-424, MA-425, MA-427, MA-429, MA-432, MA-433, MA-434, MA-436, MA-437, MA-441, MA-442, MA-443, MA-444, MA-445, MA-446, MA-447, MA-448, MA-449, MA-450, MA-451, MA-452, MA-454, MA-455, MA-457, MA-458, MA-460, MA-461, MA-462, MA-463, MA-464, MA-465, MA-466, MA-468, MA-469, MA-472, MA-474, MA-478, MA-481, MA-483, MA-484, MA-486, MA-487, MA-488, MA-489, MA-492, MA-496, MA-498, MA-501, MA-502, MA-506, MA-507, MA-508, MA-509, MA-510, MA-513, MA-514, MA-515, MA-516, MA-517, MA-518, MA-519, MA-520, MA-521, MA-522, MA-524, MA-526, MA-527, MA-528, MA-529, MA-530, MA-531, MA-533, MA-534, MA-535, MA-538, MA-539, MA-540, MA-543, MA-545, MA-546, MA-547, MA-548, MA-550, MA-551, MA-553, MA-554, MA-555, MA-556, MA-557, MA-558, MA-560, MA-562, MA-563, MA-564, MA-565, MA-566, MA-567, MA-569, MA-571, MA-572, MA-573, MA-575, MA-576, MA-577, MA-578, MA-579, MA-581, MA-582, MA-583, MA-584, MA-585, MA-586, MA-588, MA-589, MA-590, MA-591, MA-592, MA-593, MA-594, MA-595, MA-596, MA-597, MA-598, MA-599, MA-600, MA-601, MA-602, MA-603, MA-604, MA-605, MA-606, MA-607, MA-610, MA-611, MA-614, MA-616, MA-617, MA-618, MA-620, MA-621, MA-622, MA-623, MA-624, MA-626, MA-627, MA-628, MA-629, MA-630, MA-631, MA-632, MA-633, MA-634, MA-635, MA-636, MA-637, MA-639, MA-640, MA-641, MA-643, MA-644, MA-646, MA-647, MA-649, MA-650, MA-651, MA-652, MA-653, MA-655, MA-658, MA-660, MA-661, MA-663, MA-664, MA-665, MA-669, MA-670, MA-671, MA-672, MA-673, MA-674, MA-675, MA-676, MA-677, MA-679, MA-680, MA-681, MA-686, MA-688, MA-689, MA-690, MA-692, MA-693, MA-694, MA-695, MA-697, MA-699, MA-701, MA-702, MA-704, MA-705, MA-707, MA-708, MA-709, MA-710, MA-711, MA-712, MA-713, MA-714, MA-715, MA-716, MA-718, MA-719, MA-721, MA-722, MA-724, MA-728, MA-729, MA-730, MA-731, MA-732, MA-733, MA-734, MA-736, MA-738, MA-739, MA-740, MA-741, MA-742, MA-743, MA-744, MA-746, MA-748, MA-749, MA-751, MA-752, MA-753, MA-755, MA-756, MA-757, MA-758, MA-760, MA-761, MA-762, MA-764, MA-765, MA-766, MA-767, MA-768, MA-771, MA-772, MA-773, MA-775, MA-776, MA-777, MA-781, MA-783, MA-784, MA-785, MA-786, MA-787, MA-788, MA-789, MA-790, MA-791, MA-792, MA-794, MA-795, MA-796, MA-797, MA-798, MA-799, MA-800, MA-801, MA-802, MA-803, MA-804, MA-805, MA-806, MA-807, MA-809, MA-810, MA-811, MA-813, MA-816, MA-817, MA-818, MA-819, MA-821, MA-822, MA-823, MA-824, MA-825, MA-826, MA-827, MA-828, MA-829, MA-830, MA-832, MA-833, MA-834, MA-835, MA-836, MA-837, MA-838, MA-840, MA-841, MA-842, MA-843, MA-844, MA-845, MA-848, MA-849, MA-851, MA-852, MA-853, MA-856, MA-857, MA-858, MA-859, MA-860, MA-861, MA-862, MA-863, MA-864, MA-865, MA-866, MA-867, MA-869, MA-871, MA-872, MA-873, MA-874, MA-876, MA-877, MA-878, MA-879, MA-880, MA-881, MA-882, MA-883, MA-886, MA-887, MA-889, MA-894, MA-902, MA-903, MA-904, MA-915, MA-921, MA-923, MA-930, MA-931, MA-932, MA-933, MA-934, MA-939, MA-940, MA-945, MA-947, MA-949, MA-951, MA-952, MA-953, MA-954, MA-955, MA-957, MA-959, MA-961, MA-962, MA-964, MA-966, MA-968, MA-975, MA-976, MA-977, MA-981, MA-982, MA-983, MA-984, MA-985, MA-986, MA-987, MA-989, MA-990, MA-991, MA-992, MA-994, MA-996, MA-997, MA-998, MA-999, MA-1003, MA-1004, MA-1005, MA-1006, MA-1007, MA-1008, MA-1009, MA-1010, MA-1011, MA-1012, MA-1013, MA-1014, MA-1015, MA-1016, MA-1017, MA-1018, MA-1019, MA-1020, MA-1022, MA-1024, MA-1025, MA-1026, MA-1027, MA-1029, MA-1030, MA-1031, MA-1032, MA-1033, MA-1035, MA-1036, MA-1037, MA-1038, MA-1039, MA-1040, MA-1042, MA-1043, MA-1046, MA-1047, MA-1048, MA-1050, MA-1051, MA-1052, MA-1053, MA-1054, MA-1055, MA-1056, MA-1057, MA-1058, MA-1059, MA-1060, MA-1062, MA-1063, MA-1064, MA-1065, MA-1068, MA-1069, MA-1070, MA-1071, MA-1072, MA-1073, MA-1074, MA-1075, MA-1077, MA-1079, MA-1080, MA-1082, MA-1084, MA-1085, MA-1087, MA-1088, MA-1089, MA-1090, MA-1092, MA-1094, MA-1096, MA-1097, MA-1098, MA-1099, MA-1102, MA-1103, MA-1104, MA-1105, MA-1108, MA-1111, MA-1113, MA-1116, MA-1117, MA-1118, MA-1119, MA-1120, MA-1121, MA-1122, MA-1123, MA-1126, MA-1127, MA-1128, MA-1129, MA-1130, MA-1131, MA-1132, MA-1133, MA-1136, MA-1137, MA-1138, MA-1139, MA-1142, MA-1146, MA-1147, MA-1148, MA-1150, MA-1152, MA-1154, MA-1155.
- **NOT ESTABLISHED (93):** MA-027, MA-033, MA-040, MA-072, MA-073, MA-082, MA-089, MA-099, MA-100, MA-115, MA-125, MA-134, MA-145, MA-150, MA-196, MA-206, MA-207, MA-209, MA-217, MA-234, MA-237, MA-239, MA-240, MA-243, MA-246, MA-252, MA-267, MA-270, MA-280, MA-287, MA-323, MA-326, MA-328, MA-373, MA-382, MA-386, MA-388, MA-406, MA-410, MA-422, MA-423, MA-480, MA-493, MA-523, MA-532, MA-542, MA-574, MA-685, MA-770, MA-780, MA-846, MA-847, MA-855, MA-888, MA-890, MA-958, MA-969, MA-971, MA-972, MA-973, MA-979, MA-980, MA-1002, MA-1028, MA-1034, MA-1044, MA-1049, MA-1061, MA-1067, MA-1076, MA-1078, MA-1081, MA-1083, MA-1091, MA-1093, MA-1095, MA-1100, MA-1101, MA-1106, MA-1107, MA-1109, MA-1110, MA-1112, MA-1114, MA-1125, MA-1134, MA-1135, MA-1140, MA-1141, MA-1143, MA-1144, MA-1145, MA-1153.
- **PROMISING (329):** MA-001, MA-002, MA-003, MA-004, MA-005, MA-006, MA-007, MA-008, MA-012, MA-014, MA-015, MA-016, MA-021, MA-022, MA-023, MA-026, MA-029, MA-030, MA-031, MA-032, MA-034, MA-035, MA-036, MA-037, MA-039, MA-041, MA-042, MA-043, MA-044, MA-045, MA-046, MA-047, MA-050, MA-051, MA-052, MA-054, MA-055, MA-056, MA-057, MA-059, MA-060, MA-074, MA-075, MA-076, MA-077, MA-078, MA-079, MA-080, MA-083, MA-085, MA-087, MA-090, MA-091, MA-092, MA-093, MA-095, MA-097, MA-098, MA-103, MA-104, MA-105, MA-106, MA-107, MA-108, MA-110, MA-111, MA-117, MA-118, MA-121, MA-122, MA-124, MA-126, MA-127, MA-130, MA-131, MA-132, MA-133, MA-135, MA-136, MA-138, MA-139, MA-140, MA-141, MA-142, MA-143, MA-144, MA-146, MA-147, MA-151, MA-152, MA-153, MA-155, MA-156, MA-157, MA-158, MA-159, MA-160, MA-161, MA-162, MA-163, MA-165, MA-166, MA-167, MA-168, MA-169, MA-171, MA-172, MA-173, MA-174, MA-175, MA-176, MA-177, MA-178, MA-179, MA-181, MA-182, MA-183, MA-185, MA-187, MA-189, MA-190, MA-191, MA-192, MA-193, MA-194, MA-195, MA-198, MA-200, MA-202, MA-216, MA-218, MA-221, MA-222, MA-223, MA-224, MA-225, MA-226, MA-227, MA-228, MA-229, MA-230, MA-232, MA-233, MA-236, MA-238, MA-241, MA-244, MA-245, MA-249, MA-250, MA-251, MA-255, MA-258, MA-268, MA-276, MA-277, MA-282, MA-285, MA-291, MA-293, MA-295, MA-300, MA-312, MA-313, MA-314, MA-316, MA-321, MA-325, MA-330, MA-334, MA-336, MA-339, MA-340, MA-343, MA-344, MA-345, MA-346, MA-348, MA-350, MA-354, MA-363, MA-365, MA-380, MA-381, MA-384, MA-390, MA-394, MA-396, MA-398, MA-400, MA-402, MA-404, MA-408, MA-409, MA-411, MA-412, MA-414, MA-415, MA-420, MA-421, MA-426, MA-428, MA-430, MA-431, MA-435, MA-438, MA-439, MA-440, MA-453, MA-456, MA-459, MA-467, MA-470, MA-471, MA-473, MA-475, MA-476, MA-477, MA-479, MA-482, MA-485, MA-490, MA-491, MA-494, MA-495, MA-497, MA-499, MA-500, MA-503, MA-504, MA-505, MA-511, MA-512, MA-525, MA-536, MA-537, MA-541, MA-544, MA-549, MA-552, MA-559, MA-561, MA-568, MA-570, MA-580, MA-587, MA-608, MA-609, MA-612, MA-613, MA-615, MA-619, MA-625, MA-638, MA-642, MA-645, MA-648, MA-654, MA-656, MA-657, MA-659, MA-662, MA-666, MA-667, MA-668, MA-678, MA-682, MA-683, MA-684, MA-687, MA-691, MA-696, MA-698, MA-700, MA-703, MA-706, MA-717, MA-720, MA-723, MA-725, MA-726, MA-727, MA-735, MA-737, MA-745, MA-747, MA-750, MA-754, MA-759, MA-763, MA-769, MA-774, MA-778, MA-779, MA-782, MA-793, MA-808, MA-812, MA-814, MA-815, MA-820, MA-831, MA-839, MA-850, MA-854, MA-868, MA-870, MA-875, MA-884, MA-885, MA-901, MA-919, MA-935, MA-956, MA-960, MA-967, MA-978, MA-988, MA-993, MA-995, MA-1000, MA-1001, MA-1021, MA-1023, MA-1086, MA-1115, MA-1124, MA-1149, MA-1151.

All per-ID evidence is retained in experiment directories and `CLAIM_LEDGER.csv`. The MA-545 alternative protocol remains on its dedicated branch and is cross-referenced in its reconciliation note.
## 2026-10-08 research sweep

New directions are cross-model cache translators, neural graphics and 4D Gaussian fields, speaker-adaptive synthesis, generative flow/solver coordinates, and cross-model stitching. They are **UNTESTED**. See [current research notes](../../docs/phase2/MIRROR_APPLICATION_RESEARCH_NOTES_2026-10-08.md). The new cross-model cache lane distinguishes exact MA-691 algebra from approximate learned transfer.

## Twelfth literature intake — 2026-10-08

Additional Mirror m insertion targets: neural video chunk sharing (NerVast/DCVC-UF), partial learned equivariance, spiking thresholds/time gains, physical photonic phase configurations, beamforming/CSI/RIS and personalized HRTF neural fields. All candidates are UNTESTED and require native efficient controls, full bytes and domain runtime/energy. See [twelfth sweep notes](../../docs/phase2/MIRROR_APPLICATION_RESEARCH_NOTES_2026-10-08_TWELFTH_SWEEP.md) and PA266..295.

## Thirteenth research intake — 2026-10-08

- Material interatomic potentials (MACE/NequIP/MatterSim): a structured m must preserve energy/force consistency and beat sparse/frozen transfer.
- MRI inverse problems (VarNet/MoDL/DUNE): constrain m to learned priors while enforcing k-space data consistency.
- Variational quantum circuits (TensorHyper-VQC): assess generated m at physically compiled gate depth, noise and shot costs.
- Visual prompting/streaming memory (CoCoOp/MaPLe/SAM2): compare native prompt generator and object-memory storage.
- ANN index/late interaction (RaBitQ/ColBERTv2/PLAID/QINCo): rank retrieval at real encoded index bytes and latency; gauge rotations are not new functions.

[Research note](../../docs/phase2/MIRROR_APPLICATION_RESEARCH_NOTES_2026-10-08_THIRTEENTH_SWEEP.md) • PA296–325 • MA996–1045. New candidates remain UNTESTED.

## Fourteenth literature intake

Native methods Chronos/TimesFM/Moirai/PatchTST/TRACE, DHE/TT-Rec/QR/MMoE, and DOFA/AnySat/CROMA/TerraMind are **mandatory strong controls** for new MA-1046..1095 hypotheses. Evaluate new m beyond native input conditioning, table-free embeddings, wavelength-conditioned hypernetworks, and sensor fusion. See [fourteenth research notes](../../docs/phase2/MIRROR_APPLICATION_RESEARCH_NOTES_2026-10-08_FOURTEENTH_SWEEP.md).

## Fifteenth direct-prior intake

Existing methods **Compress then Serve, CtM, EigenLoRAx, MetaTT, GLoRA, LRAgent and PReCache** already share adapter bases or canonical KV cache state. The distinct Mirror question is whether structured m gives incremental useful functionality, bytes and runtime gains beyond these methods on natural tasks. Compare only gauge-invariant task-delta geometry. See [fifteenth research note](../../docs/phase2/MIRROR_APPLICATION_RESEARCH_NOTES_2026-10-08_FIFTEENTH_SWEEP.md) and [audit intake](research_intake/natural_lora_orbit_20261008/README.md).

## Sixteenth research intake — 2026-10-08

KG relation rotations (RotatE, TuckER, QuatE, PairRE), EXIF/device-aware ISPs (ParamISP, Uni-ISP), deployable dynamics adaptation (UP-OSI, RMA, CoRMA) and room/source acoustic neural fields (NAF, TA-RIR) are **existing directly conditioned-function baselines**. A new Mirror code m earns credit only for marginal useful function/byte improvement versus its corresponding native conditioner, with natural held-out relations/cameras/physics/rooms and true physical runtime/cost. New MA1116..1155 are all UNTESTED.

## Main scientific findings

- Aligned functional variation often admits a compact Mirror View, including experts, QKV, future heads, depth and structured codecs.
- Arbitrary unrelated functions are not made independent by cheap address combinatorics; private residuals are often necessary.
- In many cases a simple baseline (MQA, broadcast, FiLM, rank-1/2) wins or dominates the Mirror candidate.
- Many promising byte points have unfavorable eager runtime.
- MA-691 establishes an exact canonical KV-cache reuse algebra within specified transform conditions; optimized end-to-end cache switching is not yet established.

## Concurrency and truth policy

- The **1155-row** `IDEA_REGISTRY.csv` is authoritative for status and candidate identity. Do not merge or overwrite it with an older 254-row experiment checkout.
- `CLAIM_LEDGER.csv` and each experiment's `VERIFICATION.json` are the evidence index; `STATUS_BOARD.md` is an operational cache.
- Before allocating an ID or starting work, re-read the live registry and search for experiment branches.
- Preserve old branches, failed results, exploratory data and locked protocols. No automatic merge to main.

## Registry-driven continuation

MA-516 is audited and integrated as FAIL: PCA rank-4 reduced explicit intervention bytes to 34.6% with low vector NRMSE, but explicit and compressed interventions all had 0% held-out task accuracy. This is scoped to the tested GPT-2 support-delta extraction/injection. The registry is authoritative; the next untested P0 is MA-517, function-vector Mirror composition. Earlier cached pointers to MA-483 are stale.

MA-517 is audited and integrated as FAIL: on pinned GPT-2, direct ICL, query-only, raw-sum, layer-factorized, and single-vector conditions all had 0% exact accuracy across 9 fresh world-seed banks. Raw and factorized payloads were equal at 99,945B. This is scoped to the tested synthetic composition and support-delta vectors.

MA-518 is audited as a task-quality FAIL; its factorization comparison is NOT ESTABLISHED because inference ignored the stored procedure/domain codes. Direct ICL was valid at 31.25%, but all interventions scored 0% across nine fresh banks. Do not treat the smaller 11,993B payload as a quality-matched Mirror compression result.

MA-520 is FAIL: K8 product quantization reduced vector bytes to 27.7% of explicit but explicit, PCA and PQ interventions all had 0% task accuracy; vector NRMSE was .1755 and NLL was worse than explicit. Together MA-518/520 show repeated failure of prompt-delta interventions to produce useful task behavior; MA-518 also had a factor-decoder defect. This FV compression subfamily is paused for redesign of the causal extraction/measurement interface. Resume only with head-specific causal vectors and a valid task-native quality gate; continue the registry queue in other families.

MA-521 is FAIL: a demo encoder recovered task identity only 25% of the time while direct ICL reached 37.5%; oracle and compiled function-vector executions had 0% task accuracy, and compiled bytes exceeded the explicit FV+ID bank. Across MA-518/520/521, no prompt-delta FV execution produced task utility; MA-518 additionally had a factor decoder defect. This meets the family pause criterion: defer further FV variants until a causal extraction/execution interface and valid matched generic encoder are established.

MA-526 remains SCREENING / NOT ESTABLISHED: the CPU fresh run was interrupted without metrics or serialized payloads. Development showed no Mirror-specific uplift over independent/generic codes, and the attempted fresh row IDs may be contaminated. A future amended run needs new row IDs, batched inference, SAE semantic validation, full sequence scoring, and interrupt-safe artifacts.

MA-527 FAILs on the frozen development causal-quality gate in two distinct protocol branches (reported separately; no fresh result). Both save incremental intervention bytes but lose materially to explicit FVs, and the complete SAE deployment payload can exceed the explicit baseline. MA-526/527 show the current SAE feature span is poorly aligned or the scoring/implementation path is not yet trustworthy. Pause the shared SAE-feature family before MA-528/530 until feature semantics and causal measurement are redesigned; current MA-526/527 results do not establish any fresh-data benefit. Next P0 outside this held family: MA-539.

MA-539 is a scoped FAIL for function-vector-specific value. Fact: the exact finite-state synthetic packet task achieved 100% packet accuracy at 468B shared address versus 1,245B repeated slot addresses. The FV, PTP, generic latent, and oracle rule-ID payloads were identical in bytes/hash/output, so ordinary shared-address factorization explains the savings. Protocol amendment timing was imperfect; no neural or language-model claim follows.

MA-540 FAILs the registered Mirror-specific comparison in two separately preserved development protocols; fresh remained sealed. In the first, native tied operator-ID control is exact, 14B smaller and far cheaper per packet than FV. In the second, FV misses the .99 quality gate in one world and native tied-ID outputs match at 14B fewer bytes. Together with MA-539 (generic shared latent equals FV), the same structural cause is repeated: function identity/state passing is captured by ordinary codes, with no FV-specific benefit. Pause the sequential function-vector family; defer further variants until a design can beat matched native/generic controls.

MA-546 FAILs as a useful multiplicity/compression application but confirms an important boundary: compensated hidden-coordinate views can be function-invariant gauge choices, while unpaired transforms change outputs only with larger serialized state. The Pythia branch has verified weights, fresh worlds, and exact replay; a separate fixed linear block reproduces the symmetry mechanism but lacks model-hash provenance. Address count is not function count.

MA-547 FAIL: the synthetic locality edit missed its frozen efficacy gate in one development seed. The simpler gated scalar bias exactly matched edit efficacy/locality at 3,026B versus Mirror at 35,990B; matched gated RoseLoRA was also equivalent. Fresh stayed sealed.

MA-550's 2-dev + 3-fresh synthetic allocation screen passes reconstruction but FAILs Mirror-specific attribution: all selected functions reduce to native sparse output biases plus ReFT/shared output-basis codes. Actual state is 19,682B and decode proxy 412.1M FLOPs/bank. Verification JSON has a contradictory nested fresh flag; the audit addendum preserves and discloses this while retaining fresh rows/hashes.

MA-551 FAIL: Givens views recover an aligned synthetic function bank in fewer bytes than independent FiLM, but miss the frozen fused-throughput gate in both development worlds and exactly alias a native Givens adapter. Fresh stayed sealed.

MA-553 FAIL: task×layer rank-4 FiLM factorization and direct coefficients are the same function at the same 5,204B, but miss held-out output quality badly (nMSE 4.93). A smaller HyperFormer-like generator also misses quality; fresh stayed sealed.

MA-554 FAILs Mirror-specific attribution: on an aligned synthetic rotation orbit, the direct two-basis coefficient control is byte- and function-identical to Mirror (973B, zero held-out nMSE). Fresh stayed sealed.

MA-556 FAILs the registered storage frontier and Mirror-specificity test. Sparse private residuals restore oracle synthetic operator quality only after their bytes erase the savings (at rho=.1, 2,548B versus 2,539B independent; at higher heterogeneity, roughly half the entries become private). Fresh stayed sealed.

MA-557 FAILs Mirror-specificity: across three widths, direct channel gains exactly equal the Mirror functions and bytes (1,016B); ordinary independent-width storage is 1,249B. Plain nested prefix is smaller but loses quality (mean nMSE .06485). Fresh stayed sealed.

MA-558 FAILs Mirror-specificity but shows strong aligned factorization: six held-out width/layer mixes reconstruct exactly at 1,364B versus a 27,564B flat table. Native prefixes are smaller but inaccurate; ordinary direct factorized coefficients exactly match Mirror. Fresh stayed sealed.


MA-775 is complete as a scoped synthetic FAIL: rank-2 views reproduce eight heldout contractive residual blocks at nRMSE 1.86e-8, 970B vs 1,927B independent, with all inverse solves converged; compute is 2x and native factorization exactly aliases Mirror. Fresh sealed. No trained i-ResNet claim. Dedicated branch: `research/ma-775-iresnet-residual-view-20261109`.


MA-780 is complete as NOT ESTABLISHED for a cross-family frontier: source evidence from MA-771/772/775 has three exact native aliases, but uses distinct synthetic task banks, dimensions and compute measures. No pooled score was calculated; trained OFT/INNSteer controls and common fresh tasks are absent. See `experiments/mirror_applications/ma-780-invertible-view-frontier/README.md`. Next eligible P0: MA-781.


MA-781 is complete as a scoped synthetic FAIL: a rank-2 layer×expert code reaches heldout operator nRMSE .01866 at 2,803B vs 4,271B independent; MAC proxy is 194 vs 64 per role, and native bilinear factorization exactly aliases Mirror. No trained MoRE or language-model claim. Dedicated branch: `research/ma-781-more-depth-views-20261109`. Next eligible P0: MA-783.


MA-783 is complete as a scoped synthetic FAIL: a global pool plus Givens layer codes reaches routed nRMSE 1.0e-7 at 2,590B vs 5,158B independent, but raises MAC 33%, CPU time ~1.9×, and exactly aliases native direct-angle Givens. No trained UniPool claim. Dedicated branch: `research/ma-783-unipool-layer-view-20261109`. Next eligible P0: MA-784.


MA-784 is complete as a scoped synthetic FAIL: K=1 plus four role codes reaches heldout nRMSE 7.8e-8 but saves only 11.4% actual bytes vs independent K=4, below the frozen 25% gate; MAC rises 12.5%, CPU time is ~4.5× K=1 no-view, and native Givens exactly aliases Mirror. MA-783/784 pause further UniPool direct-angle Givens-only variants. Dedicated branch: `research/ma-784-adaptive-pool-multiplicity-20261109`. Next eligible P0: MA-785.


MA-785 is complete as a scoped synthetic FAIL: aligned rank-2 shared residuals recover heldout experts at nRMSE 5.2e-8 using 4,462B vs 9,189B independent, but native low-rank decompression exactly matches. At σ=.05, rank-8 private residual leaves .0377 error and rank-12 costs 22,933B vs 9,176B independent. Dedicated branch: `research/ma-785-msmoe-residual-respecialization-20261109`. Next eligible P0: MA-786.


MA-786 is complete as a scoped synthetic FAIL: frequency-weighted centers plus rank-2 codes reconstruct aligned members at nRMSE 6.7e-8 using 11,106B vs 31,260B independent, but exactly alias native PCA; at heterogeneity .10, private rank-16 costs 74,214B vs 31,177B independent. MA-785/786 pause further M-SMoE shared-basis member-code variants. Dedicated branch: `research/ma-786-merged-expert-code-bank-20261109`. Next eligible P0: MA-787.


MA-787 is complete as a synthetic FAIL for Mirror specificity. At σ=0, a 32-example child code reaches heldout nRMSE 5.9e-8 at 1,678B and zero updates; full continued pretraining gets .00091 at 3,442B and 3,200 updates. The code exactly aliases native LoRA; at σ=.05 its heldout error is .241. MA-789 is a scoped FAIL: a global rank-3 subspace saves 34.2% bytes and beats per-cluster SVD for aligned synthetic experts, but exactly aliases native PCA and misses quality at σ=.05. MA-788 is a scoped FAIL for Mirror specificity: utility-ranked K=2 copies plus codes reach weighted nRMSE .041 at 3,828B vs 9,266B all-copy and .339 random K=2; the code exactly aliases rank-1 LoRA, and the utility ranking is synthetic. MA-790 is a scoped FAIL: raw sparse SIMoE-style codes use 6,011B at zero error; PCA factorization only saves a little at rank1 but nRMSE is .970, while rank16 exact recovery costs 13,564B; native PCA aliases exactly. MA-791 is a scoped FAIL: rank-1 residual codes recover aligned pruned experts at nRMSE 1.9e-8 and 28.9% fewer bytes than full storage, but exactly alias native PCA; at σ=.05 the code fails and private rank-4 exceeds full storage. MA-792 is a scoped FAIL: routing-free self-activation balances (.249–.251) and reaches .010 nRMSE on the aligned world, but Mirror payload exceeds the central top-1 baseline and exactly aliases native low-rank; at σ=.05 error is .238. Dedicated branch: `research/ma-787-upcycling-symmetry-code-20261109`. Next eligible P0: MA-789.


MA-789 is complete as a scoped synthetic FAIL: a global rank-3 basis reaches heldout nRMSE 7.9e-8 at 4,938B vs 7,510B independent and outperforms per-cluster SVD in the aligned world, but native PCA exactly aliases it; σ=.05 heldout error is .316. Dedicated branch: `research/ma-789-cluster-aware-svd-upcycling-20261109`. Next eligible P0 by registry order: MA-788.


MA-788 is complete as a scoped synthetic FAIL for Mirror specificity. Utility-ranked K=2 physical copies plus codes reach weighted nRMSE .041 at 3,828B vs 9,266B all-copy; random K=2 remains .339. The all-View code exactly aliases native rank-1 LoRA, and utility scores were known by construction. Dedicated branch: `research/ma-788-utility-weighted-duplication-20261109`. Next eligible P0: MA-790.


MA-790 is complete as a synthetic FAIL: raw top-2 sparse codes use 6,011B at zero error; rank1 factorization uses 5,408B but heldout nRMSE is .970, and rank16 reaches 1.1e-7 at 13,564B. Every factorized Mirror row exactly aliases native PCA. Dedicated branch: `research/ma-790-simoe-sparse-code-factorization-20261109`. Next eligible P0: MA-791.


MA-791 is complete as a scoped synthetic FAIL: rank-1 views recover aligned pruned members at nRMSE 1.9e-8 using 6,403B vs 9,001B independent, but native PCA exactly aliases the View. At σ=.05 error is .302; private rank-4 costs more than the independent bank. Dedicated branch: `research/ma-791-reap-pruned-expert-recovery-20261109`. Next eligible P0: MA-792.


MA-792 is complete as a scoped synthetic FAIL: routing-free self-activation reaches .997 mode accuracy and .010 nRMSE with balanced loads, but costs 1,971B vs 1,659B for central top-1 and exactly aliases native low-rank output/prototype codes; at σ=.05 output error is .238. Dedicated branch: `research/ma-792-routing-free-mirror-selfactivation-20261109`. Next eligible P0: MA-794.


MA-847 is NOT ESTABLISHED: the exploratory screen has support-span failure and teacher-oracle leakage, so preserved fresh rows are invalid. A corrected protocol requires new seeds. Next eligible P0: MA-848.


MA-848 Amendment 01: synthetic 8×6 task/episode factors have zero heldout nRMSE/reset leakage; native factorization 6,760 B, Mirror 6,764 B, independent 49,488 B. Native and Mirror query MACs are equal (104,448); both factorized methods cost 6.25% more than full matrices. Corrected state bytes, same-object reset and serialization roundtrip are verified. MA-849 is P1 and deferred; its fresh seeds 37/59 were accidentally invoked and are burned. Next eligible P0: MA-851.


MA-851 is a scoped synthetic FAIL for Mirror attribution with a positive native state-compression result: rank-2 delta state fresh nRMSE 1.26e-7/1.23e-7, 1,085 B Mirror vs 4,407 B full (75.4% fewer), and 4,096/3,072 update/query MACs vs 33,280/24,576. Native low-rank state exactly matches at 1,065 B. Next eligible P0: MA-852.


MA-852 is a scoped synthetic FAIL for Mirror attribution: native scalar task gate and Mirror both have zero error at 8,788 B with identical compute; redundant full per-task lambda-I operators cost 16,946 B. Fixed scalar is smaller but misses retention (fresh nRMSE .346/.263). Next eligible P0: MA-853.


MA-853 is a scoped synthetic FAIL for Mirror attribution: 4×4 role functions have zero heldout error for native/Mirror/MAP-Hadamard; native and Mirror are both 1,864 B/32,768 query MACs, full pair matrices 66,122 B/524,288, MAP/Hadamard 3,400 B/33,024. Next eligible P0: MA-855.


MA-855 is NOT ESTABLISHED for the broad frontier: one synthetic low-rank linear task family and a CAVIA-style context proxy only. In-scope Mirror/native low-rank states alias exactly; full Delta is more accurate at lower compute. See its experiment report. The direct DeltaNet state-view family MA-851/852/853 has three consecutive native-parameterization aliases and is paused pending a genuinely distinct mechanism. Next eligible P0: MA-856.


MA-856 is a scoped FAIL for Mirror-specific attribution and misses its all-seed quality gate: the selected line worst-grid accuracy is 2.22 pp below the standard MLP on seed 61. Endpoint+codes use 22,665 B vs 182,743 B for 17 materialized line states, but the independent two-model bank uses 22,477 B and has higher mean accuracy. Native alpha and Mirror m=2alpha−1 logits match exactly. Dedicated branch: `research/ma-856-neural-subspace-coordinate-20261111`. Next eligible P0 by registry order: MA-857.


MA-857 is a FAIL for the preregistered quality/storage frontier and Mirror-specific attribution. Fresh worst-grid accuracy .886/.872/.894 trails the pooled model by 5.19–6.85 pp; simplex payload 33,215 B exceeds the independent three-model bank by 128 B and the pooled model is 11,933 B. Ten materialized views cost 107,563 B. Mirror/native barycentric logits differ by at most 2.86e-6. Dedicated branch: `research/ma-857-shared-learned-simplex-20261111`. Next eligible P0: MA-858.


MA-858 FAIL: a learned 3x3 quadratic Bezier surface reaches only .733–.739 worst-grid accuracy against pooled .887–.919. Nine controls cost 97,399 B, 2.22x the independent four-model bank and 8.16x a pooled model; the 25-view materialized grid costs 268,599 B. Native and Mirror chart logits match exactly. Dedicated branch: `research/ma-858-bezier-surface-chart-20261111`. MA-859 is P1; next eligible P0 is MA-860.

Model-manifold diagnostic after MA-856/857/858: native line, barycentric, and Bezier charts exactly or numerically reproduce the Mirror coordinate. Pause experiments that only rename continuous chart coordinates. MA-860 has been tested as new-task projection against random rank-3 and full fine-tuning; all fail the transfer/storage gate. Continue to MA-862 symmetry alignment; see [diagnostic](../../docs/phase2/MODEL_MANIFOLD_MIRROR_COORDINATE_DIAGNOSTIC_2026-11-11.md).


MA-860 FAIL: on a held-out 270° Digits task, rank-3 learned code scored .375/.394/.419, random rank-3 .381/.486/.419, and full fine-tune .786/.725/.681. Base+basis+code is 41,301 B vs 11,933 B for a full model; Mirror/native coefficient outputs are identical. The continuous chart coordinate family diagnostic remains in force. Dedicated branch: research/ma-860-new-task-subspace-projection-20261111. MA-861 is P1; MA-862 symmetry alignment is complete and failed its gate. Next P0: MA-864 shared manifold with private residual.


MA-862 FAIL: activation-correlation Hungarian alignment improved mean rotated-Digits surface accuracy by only .44–1.07 pp and had inconsistent worst-grid changes (-.83 to +1.94 pp); pooled control scored .842–.860. Raw four-model bank is 43,827 B; retaining raw weights plus alignment indices costs 45,799 B. Native/Mirror coordinates match exactly. Dedicated branch: research/ma-862-symmetry-aligned-mode-surface-20261111. MA-863 is P1; MA-864 private-residual screen completed. MA-865 common task-coordinate tournament also failed: SVD rank3 saves 5.6% at an 8.5–9.6 pp loss; rank4 is larger than independent storage; Mirror/native alias. Next P0 outside the paused chart lane: MA-866 collective-inference policy coordinate.


MA-864 FAIL: private rank-1 fc2 residual lifts rank-3 shared-code accuracy by 6.7–16.1 pp and beats rank-6 basis, but remains 13.3–32.8 pp below full tune. Actual shared+basis+private payload is 41,997 B vs 11,933 B full model. Mirror/native coefficients alias exactly. Dedicated branch: research/ma-864-off-manifold-private-residual-20261111. MA-863 is P1; next P0 MA-865 is the common task-coordinate tournament.


MA-865 FAIL: common four-rotation tournament found SVD rank3 at 41,365 B vs 43,827 B independent bank (5.6% smaller) with .870–.882 mean accuracy vs .966–.967; rank4 restores quality at 51,093 B. Task soup is 11,933 B but scores .660–.683. Random rank3 scores .840–.845. Mirror/native coefficients alias exactly. Dedicated branch: research/ma-865-task-coordinate-tournament-20261111. Next P0 outside paused chart-coordinate lane: MA-866.


MA-866 FAIL for Mirror-specific attribution; the collective-inference screen meets its fixed communication/quality gates. Best one-agent admission has nMSE .058–.060 vs centralized .042, uses 8/256 messages (48/1,536 B) over eight query functions. Mirror program is 38 B and selects exactly the same agents as the 24 B native type/reliability rule. Observation-only boundary held. Dedicated branch: research/ma-866-mesh-admission-policy-code-20261111. Next P0 MA-867 tests factorized agent-role × query codes.


MA-867 FAIL for Mirror-specific attribution: rank-2 factorization generalizes heldout pairs (MAE ≤.0002), matches oracle MSE, uses 136 B vs 271 B flat and 16 vs 64 messages; native MF decoder is identical. Synthetic low-rank specification match only. Dedicated branch: research/ma-867-mesh-role-query-factorization-20261111. MA-868 is P1; next P0 MA-869 tests carrier connectivity.


MA-869 FAIL for Mirror-specific attribution. On three fresh synthetic line worlds, connectivity-aware selection stayed within 0.02 nMSE of reachable-central collection (.08457 vs .08088 mean), used 84 vs 164 mean message-hop bytes, and made no disconnected selections. Ignoring the cut failed on seed 733 (nMSE .299). The native rule and Mirror address table select identically; actual schema+policy payloads are 17 B and 19 B. Dedicated branch: research/ma-869-carrier-connectivity-allocation-20261111. Next P0: MA-871 structural-composition module-reuse coordinate.


MA-871 FAIL for Mirror-specific attribution. On three fresh rank-2 synthetic module-composition worlds, the 8-shot rank-2 code passed quality in every world (max world mean MSE .000801; worst task .002357) and six-task payload was 408 B vs 488 B independent (16.4% smaller). It costs 3x decoder MACs (120 vs 88 total proxy), and native PCA aliases Mirror exactly. No natural task, neural, or PA234 reproduction claim. Dedicated branch: research/ma-871-module-reuse-structure-20261111. Next P0: MA-872 discrete structural hypotheses.


MA-872 FAIL for Mirror-specific attribution; discrete native codebook utility passed this synthetic screen. Across three fresh worlds, it met the MSE gate at 2 shots (max world mean .0000211; worst heldout task .0000325), versus 4 shots for continuous rank-2 and 16 for independent coefficients. Sixteen-task payloads were 569 B discrete, 489 B continuous, 809 B independent. Native nearest-codebook exactly matches Mirror choice/function/bytes. Known prototypes only; no unseen-rule or neural result. Dedicated branch: research/ma-872-discrete-composition-hypotheses-20261111. Next P0: MA-873 module identity × recombination-rule factorization.


PA234 family ruling: pause MA-873 as currently specified after two consecutive Mirror-specific FAILs with the same structural cause. MA-871 continuous structure exactly aliases native PCA; MA-872 discrete address exactly aliases a native codebook. The native methods show scoped synthetic utility, but Mirror adds no distinct function. Keep MA-873 UNTESTED pending a redesigned heldout-composition/adaptation mechanism and native tensor-factorization control. See [family diagnostic](../../docs/phase2/STRUCTURAL_COMPOSITION_MIRROR_FAMILY_DIAGNOSTIC_2026-11-11.md). Next P0 outside this paused family: MA-874 stable-synapse gain/context state.


MA-874 FAIL for Mirror-specific attribution; frozen-reservoir gain state passed its narrow synthetic gates. At 1 support sequence, max world mean MSE was .000367, worst task .002232; reset replay error was 8.9e-16. Sixteen-task payload was 264 B for gain state, 584 B for independent readout, and 648 B for the tested fast-decay updates. Native PCA/context-gain exactly aliases Mirror; the fast-weight control is narrow and misses quality. No trained RNN or PA235 reproduction claim. Dedicated branch: research/ma-874-stable-synapse-gain-code-20261111. Next P0: MA-876 cross-model KV translator factorization.


MA-876 FAIL: on heldout Pythia-70M→SmolLM2-135M, a rank32 shared map basis cuts three-pair translator bytes 91.96% (7,590,286→609,934 B), but compressed next-token NLL is 3.11/3.77/5.34 nat worse than independent full ridge maps in the three fresh Wikitext worlds; gate was .05. Full ridge maps are also 1.61–3.43 nat worse than native target prefill. Native PCA code aliases Mirror; GPU unavailable. Single pair, CPU only. Dedicated branch: research/ma-876-shared-kv-translator-basis-20261111. Next P0: MA-877 position-free KV transfer after inverse RoPE.

MA-877 FAIL: on Pythia-70M→SmolLM2-135M, inverse-RoPE position-free full maps improve on direct RoPE ridge by 0.35–1.29 nat but remain +0.82 to +2.97 nat above target-native NLL. Frozen rank32 is +12.35/+16.44/+13.61 nat above native in fresh seeds 983/997/1009. Actual serialized payload falls 80.871% (2,996,165→573,125 B, including header/pair metadata), with quality failure in all seeds and native PCA alias. Re-evaluation reproduces prompt IDs, byte counts and all gate verdicts; NLL values vary by at most 0.02051181 nat across CPU runs. Dedicated branch: research/ma-877-position-free-kv-transfer-20261111. Next P0: MA-879 attention-sensitive Mirror cache code calibration.


MA-878 FAIL: Pythia-70M→SmolLM2-135M attention-matched head support beats fixed [0,4,7] by +0.158 nat in seed 983, then loses by 0.384/0.217 nat in seeds 997/1009. Rank32 shared PCA saves 80.871% actual translator bytes (2,996,165→573,125 B), but is +7.48 to +14.52 nat vs native and +5.64 to +12.42 nat vs full maps. Prompt identity/byte checks pass; all quality gates fail. CPU only, one pair/corpus, no generation claim. Dedicated branch: research/ma-878-head-matched-cachebridge-20261111. Next P0: MA-879 attention-sensitive Mirror cache code calibration.


MA-879 FAIL: target-loss optimization of fixed-support rank32 shared KV codes lowers NLL vs PCA by mean 0.56 nat, but misses the ≥0.10 improvement threshold in two seeds and is +5.96 to +8.46 nat vs native and +4.34 to +5.75 vs full ridge in all three. Payload is 573,125 vs 2,996,165 B (80.87% reduction); all byte gates pass but quality fails. Tuned logit KL is 6.96–8.58 nat. Direct low-rank coefficient optimization aliases the Mirror coordinate. CPU, one pair/corpus, next-token probes only. Dedicated branch: `research/ma-879-attention-sensitive-cache-code-20261111`. Next P0: MA-880 source×target pair factorization.


MA-880 FAIL: four-model GPT-2/Pythia-70M/Pythia-160M/SmolLM2 ordered-pair cycle, with two development and two whole-pair fresh directions. RoPE-corrected rank-1 source×target×role CP maps are +9.74 to +42.20 nat worse than full ridge and +13.70 to +44.05 nat worse than native in all six conditions; five of six lose to pair-calibrated PCA. Factor payload 583,915 B vs 4,594,139 B (87.29% reduction), all byte gates pass. Initial unrotated code deviation retained; corrected replay reuses same fresh row IDs and is not an independent audit. Ordinary CP alias; no Mirror-specific gain. Dedicated branch: `research/ma-880-factorized-kv-pairs-20261112`. Next P0: MA-881 MoT translator bank.


MA-881 FAIL: shared rank-32 token-routed translator views save 89.98% actual payload (600,656 vs 5,995,854 B) in all three fresh Pythia→SmolLM2 worlds, but NLL loses 10.48–18.19 nat to full MoT-style, 12.34–18.26 to single ridge, and 14.08–19.96 to native. Full MoT-style itself trails native by 1.77–4.53 nat. Ordinary PCA code alias; component screen, not full MoT. A report-only correction separated native and transferred NLL; router initialization was not seeded. Dedicated branch: `research/ma-881-mot-translator-views-20261112`. Next P0: MA-882 layer-alignment × model-pair cache transport.


MA-882 FAIL: across two Pythia→SmolLM2 pairs and three fresh seeds, fixed top-2 layer matching beats nearest-relative-depth in all six conditions. Yet rank-256 PCA loses ~4.3 nat to full maps and CP rank 8 loses 13.06–19.76 nat to full, 8.78–15.53 to PCA, and 14.46–19.82 to native. CP payload is 4,286,304 B vs 11,981,134 B full (64.2% smaller) and 5,014,068 B PCA; all storage gates pass, all quality gates fail. Full-map transfer itself is >1 nat worse than native in 4/6 conditions. Payload decode replay matches NLL within 0.00072 nat. Ordinary CP/PCA alias, no Mirror-specific benefit; prompt rows overlap across the two pair conditions. Dedicated branch: `research/ma-882-layer-pair-alignment-20261112`. Next P0: MA-883 — shared linear cache transfer with pair-specific sparse nonlinear repair.


MA-889 is complete as a FAIL: across three fresh buckets the source-KV RMS gate fell back on every Pythia-160M prompt and SmolLM2 mean NLL regret was +1.277 nat (missed +0.5 in 2/3 seeds). Combined fanout latency was lower than two native prefills in 3/3, and gate state added 30 B to the 7.79 MB full ridge maps. No map compression is claimed. Dedicated branch: `research/ma-889-confidence-cache-fallback-20261112`. Next eligible P0: MA-891.


MA-891 execution review: official C-NGP requires the Instant-NGP CUDA stack (`tinycudann` and a compiled CUDA extension) and its public README reports checkpoints are unavailable. The current environment is CPU-only and has no C-NGP checkpoint/scene assets. A different CPU field would not test the registered C-NGP control, so MA-891 remains UNTESTED (not FAIL); see `experiments/mirror_applications/ma-891-cngp-scene-code/EXECUTION_BLOCKER.md`. Next eligible P0: MA-892.


MA-892 execution review: official ReFiNe imports Kaolin SPC operations and builds Kaolin-Wisp with `FORCE_CUDA=1`; the CPU-only environment lacks CUDA/Kaolin/Kaolin-Wisp, the three demo shapes and checkpoints. It remains UNTESTED (not FAIL); see `experiments/mirror_applications/ma-892-refine-hierarchy-mirror/EXECUTION_BLOCKER.md`. Next eligible P0: MA-893.


MA-893 execution review: Instant-NGP's registered full hash-grid and fused CUDA runtime are mandatory; this environment has CPU-only PyTorch, no CUDA/nvidia-smi, no tinycudann/torch-ngp/nerfacc, and no native assets/checkpoint. It remains UNTESTED (not FAIL); see `experiments/mirror_applications/ma-893-hashgrid-mirror/EXECUTION_BLOCKER.md`. Next eligible P0: MA-894.


MA-894 is a scoped synthetic FAIL for Mirror-specific scene × tensor-component attribution. Fresh held-out nRMSE is 0.030919 / 0.000017 / 0.122319; the all-seed <=0.02 gate fails. Shared CP payloads are 1424–1426 B (about 27.4% of independent dense), but outputs/bytes/MACs exactly match native scene-mode CP; PCA is more accurate on these synthetic fields. Real TensoRF scenes, rendering PSNR and FPS remain untested. Report: `experiments/mirror_applications/ma-894-tensorf-scene-factor-mirror/RESULTS.md`. Next eligible P0: MA-895.


MA-895 execution review: official K-Planes imports `tinycudann`, and standard configs select `cuda:0`; current environment is CPU-only with no `tinycudann` or temporal dataset. It remains UNTESTED (not FAIL); see `experiments/mirror_applications/ma-895-kplanes-temporal-view/EXECUTION_BLOCKER.md`. Next eligible P0: MA-896.


MA-896 execution review: official 4DGaussians (`hustvl/4DGaussians`, `843d5ac636c37e4b611242287754f3d4ed150144`) requires CUDA rasterizer/simple-knn extensions and CUDA-bound train/render paths. The current runtime is CPU-only and has no D-NeRF/HyperNeRF/dynerf data or checkpoints. No model run was made; status remains UNTESTED, not FAIL. See `experiments/mirror_applications/ma-896-4dgs-motion-view/EXECUTION_BLOCKER.md`. Per user direction, MA-896 is skipped for now and remains UNTESTED. Next candidate: MA-897.


MA-897 execution review: official ADC-GS (`H-Huang774/ADC-GS`, `5501b8a163b564a583cca2edf251868e795c3040`) pins PyTorch 1.12.1+cu116, builds CUDA rasterizer/simple-knn extensions and uses CUDA-bound train/render paths. Current runtime is CPU-only and HyperNeRF/N3V scene assets are absent. No model run was made; status remains UNTESTED, not FAIL. See `experiments/mirror_applications/ma-897-adc-gs-anchor-motion/EXECUTION_BLOCKER.md`. MA-898 has a pure-PyTorch CPU CDF smoke path, but no registered rendered-quality/FPS run is possible without CUDA and scene data. It remains UNTESTED; advance to MA-899.


MA-898 execution review: official CC-4DGS (`KyungdaePark/CC-4DGS`, `1ba6c8f2bf76352e1ce444560996e7ff325cb412`) requires CUDA 11.8 rasterizer/simple-knn and held-out N3DV/Technicolor scenes for its registered PSNR/FPS comparison. Its pure-PyTorch CDF component passes a reduced random-weight CPU smoke (finite 16×12 output), but this is not trained-model or Mirror evidence; a pretrained-checkpoint function/bytes screen would need a separate amendment. MA-898 remains UNTESTED, not FAIL. See `experiments/mirror_applications/ma-898-cc4dgs-role-view/EXECUTION_BLOCKER.md`. Next candidate: MA-899.


MA-899 execution review: PA251 confirms spatial-temporal anchor prediction, adaptive quantization, and context entropy coding evaluated on D-NeRF/NeRF-DS splits. A bounded GitHub/public-code search for the exact title and arXiv ID did not identify official source; no implementation or scene data are present locally. The runtime is CPU-only/no CUDA, so the registered bitstream rate-distortion/random-access/render FPS frontier was not run. MA-899 remains UNTESTED, not FAIL. See `experiments/mirror_applications/ma-899-p4dgs-temporal-code/EXECUTION_BLOCKER.md`. Next candidate: MA-900 (GenSplatCodec structural × appearance Mirror code).


MA-900 execution review: PA265/arXiv 2607.24403 describes dual structure/appearance streams and geometry-guided one-step diffusion. Bounded arXiv/GitHub/public-code searches did not identify official code or checkpoints; local CPU-only runtime lacks CUDA, `diffusers`, `gsplat`, and benchmark scenes. ExGS is a distinct method and was not substituted. No codec/model or metrics; MA-900 remains UNTESTED, not FAIL. See `experiments/mirror_applications/ma-900-gensplatcodec-structure-view/EXECUTION_BLOCKER.md`. MA-901 is P1, so advance to next eligible P0 MA-902 (scene identity × time Mirror field).


MA-902 is a scoped synthetic FAIL. On three amended fresh seeds, rank-4 scene×time codes have nRMSE .02277/1.52103/.06961; two miss the .05 gate. Actual NPZ payloads are 2461–2464 B versus 17638–17682 B independent dense oracle (~86% savings), but native rank-4 factorization exactly aliases Mirror and query MAC proxy is 4.08× dense. Payload roundtrip/replay and split integrity passed. No real C-NGP/K-Planes rendering claim. Initial unregularized fresh set is preserved/excluded; amendment selected on development only. See `experiments/mirror_applications/ma-902-scene-time-mirror-field/RESULTS.md`. Next eligible P0: MA-903 canonical object Gaussians with SE3 Mirror motion code.


MA-903 scoped synthetic rigid-body screen: canonical point clouds plus six primitive SE(3) actions exactly reconstruct all heldout two-action compositions and save ~96.98% actual NPZ bytes vs materialized posed clouds. After correcting the native control, it stores identical state, outputs, and compute; Mirror-specific attribution FAILS. Transform validity, byte roundtrip, output replay, and fresh-split checks pass. Shared decode costs 1728 MAC proxy vs 0 for cached independent lookup. No learned PA252 dynamics or real rendering claim. See `experiments/mirror_applications/ma-903-se3-object-motion-view/RESULTS.md`. Next eligible P0: MA-904 action × object identity Mirror dynamics.


Neural graphics scene/object coordinate subfamily paused after two consecutive scoped synthetic FAILs for native-control attribution: MA-902 scene×time factors exactly alias native rank-4 factorization and miss quality in 2/3 fresh seeds; MA-903 canonical+SE(3) views exactly alias ordinary native SE(3) instancing after fair control correction. MA-904 remains UNTESTED pending a structurally distinct action-conditioned mechanism; no real scene/rendering claims. See `docs/phase2/NEURAL_GRAPHICS_MIRROR_DIAGNOSTIC_2026-11-13.md`. Continue outside this subfamily at MA-906 (MA-905 is P1).


MA-906 execution review: PA253 specifies a native shared speaker scale matrix; bounded exact-title GitHub search and local inspection found no NanoVoice source/checkpoint or multi-speaker corpus. CPU-only package availability does not provide the native baseline; unrelated VieNeu Nano was not substituted. No synthesis or metrics; MA-906 remains UNTESTED, not FAIL. See `experiments/mirror_applications/ma-906-nanovoice-mirror-code/EXECUTION_BLOCKER.md`. Next eligible P0: MA-907 factorized voice × layer NanoVoice View.


MA-907 execution review: same PA253 NanoVoice source/checkpoint/multi-speaker-corpus blocker as MA-906. No factorized voice-layer run or metric; MA-907 remains UNTESTED, not FAIL. See `experiments/mirror_applications/ma-907-nanovoice-layer-view/EXECUTION_BLOCKER.md`. Next candidate: MA-908 HyperTTS generator emits Mirror code only.


MA-908 feasibility review: official `declare-lab/hypertts` source and linked LTS100 checkpoint were found; repository provides preprocessing manifests/example samples but lacks raw heldout speech and speaker embedding arrays. Runtime CPU-only; no adaptation/synthesis/metric run. MA-908 remains UNTESTED, not FAIL. See `experiments/mirror_applications/ma-908-hypertts-mirror-code/EXECUTION_BLOCKER.md`. Next eligible P0: MA-909 Mixture-of-Adapters compressed into Mirror logical speaker experts.


MA-909 execution review: bounded exact-title GitHub/public-code search and local inspection found no identifiable PA255 MoA-TTS source, checkpoint or speaker test data. No model/audio run or metric; MA-909 remains UNTESTED, not FAIL. See `experiments/mirror_applications/ma-909-moa-mirror-speaker-experts/EXECUTION_BLOCKER.md`. Next candidate: MA-910 Hyper-MoA plus Mirror residual speaker code.


MA-910 feasibility review: PA256 is the mandatory native shared hypernetwork+MoA control. Bounded exact-title source search and local inspection found no official Hyper-MoA code/checkpoint or few-shot speaker data. No TTS training, synthesis, or metrics; MA-910 remains UNTESTED, not FAIL. See `experiments/mirror_applications/ma-910-hypermoa-mirror-speaker-residual/EXECUTION_BLOCKER.md`. Next eligible P0: MA-911 causal speaker-content subspace Mirror factors.


MA-911 feasibility review: official interventional-post-training-speech source found. README requires F5-TTS Apptainer-generated interventional audio from LibriTTS, WavLM features, SpeechCommands and VoxCeleb1 tests; none are available locally, and runtime lacks torchaudio/Apptainer/CUDA. Zenodo releases contain source archives only. No substitute or proxy run; MA-911 remains UNTESTED, not FAIL. See `experiments/mirror_applications/ma-911-causal-speaker-content-subspace/EXECUTION_BLOCKER.md`. Next eligible P0: MA-912 content × timbre × prosody Mirror code.


MA-912 feasibility review: StableVC's linked project page is stale; direct `yaoxunji/stablevc` contains demo assets but no runnable implementation, checkpoint, training/evaluation scripts or benchmark corpus. No substitute voice conversion model or metrics; MA-912 remains UNTESTED, not FAIL. See `experiments/mirror_applications/ma-912-content-timbre-prosody-mirror/EXECUTION_BLOCKER.md`. MA-913 is P1; next eligible P0 MA-914 HybridCodec semantic × acoustic Mirror state.

MA-914 feasibility review: official `hybridcodec/hybridcodec` unit tests pass 5/5 in isolated CPU environment, but its README describes semantic discrete + optional continuous residual and cites a differently titled paper than PA259's separate semantic/acoustic dual-stream model. No full audio/Mirror comparison ran; keep UNTESTED pending source mapping. MA-915 is P1; next eligible P0 MA-916 multi-speaker TTS speaker-adapter-bank frontier. See `ma-914-hybridcodec-semantic-acoustic/EXECUTION_BLOCKER.md`.

MA-916 remains UNTESTED: bounded exact-title review found no runnable NanoVoice, MoA-TTS or Hyper-MoA implementations/checkpoints; HyperTTS lacks matched held-out audio/evaluation assets in this environment. No matched speaker-bank frontier or quality/byte metrics. MA-915 is P1; next eligible P0 MA-917 few-shot new speaker code with private fallback. See `ma-916-speaker-adapter-bank/EXECUTION_BLOCKER.md`.

MA-917 remains UNTESTED: official HyperTTS LTS100 checkpoint is single-speaker pretraining; VCTK multi-speaker checkpoint is not published in the README, and this CPU environment lacks compatible speaker encoder/evaluation assets. No Mirror/private fallback comparison ran. MA-918 is P1; next eligible P0 is the next registered candidate in queue.

MA-919 scoped mechanism screen is PROMISING for fixed-budget learning efficiency only: analytic 2D linear-flow `(s,t-s)` view lowered held-out map MSE 48.3% and composition MSE 53.1% over native `(s,t)` across 3/3 fresh systems at equal 21,585 serialized bytes and 4,480 MLP MACs. This is an ordinary invertible time-coordinate reparameterization, not Mirror-specific freedom or increased capacity. PA260 image/FID and near-convergence remain untested. See `ma-919-flowmap-interval-mirror/RESULTS.md`. MA-920 is the next eligible P0 after P1 MA-918; MA-920 is the next candidate to inspect.

MA-920 remains UNTESTED: official CIFAR checkpoint host returns proxy 403 and the local CPU environment lacks the JAX/Flax runtime; HF ImageNet64 native weights do not provide a trained Mirror control or adequate FID path. No Mirror samples/metrics. See `ma-920-consistency-noise-view/EXECUTION_BLOCKER.md`. MA-921 is the next P0 (factorized interval endpoints).


MA-921 scoped analytic endpoint screen FAIL: learned additive endpoint codes increased held-out map MSE 73.1% mean versus native `(s,t)` on 3/3 fresh worlds, cost 7.2% more serialized state and exactly aliased ordinary endpoint embeddings. Amendment 01 is archived/excluded for unpaired initialization/data; amendment 02 is confirmatory. No PA260 image/FID conclusion. See `ma-921-factorized-flow-endpoints/RESULTS.md`. MA-922 is next P0.

MA-922 remains UNTESTED: official S4S code, native schedules and matched teacher checkpoint were not found; no generic ODE proxy was substituted. MA-923 is P1; next eligible P0 MA-924 LoRA.rar subject × style hypermerge. See `ma-922-s4s-solver-mirror/EXECUTION_BLOCKER.md`.

MA-924 remains UNTESTED: official LoRA.rar hypernetwork checkpoints exist, but no subject/style LoRA pairs or eval images are included; SDXL inference requires CUDA and this runtime is CPU-only. No held-out quality/bytes comparison. MA-925 is P0 per registry and was processed next; MA-926 follows.

Priority correction: MA-925 is P0 in IDEA_REGISTRY (an earlier queue note incorrectly listed it as P1). MA-925 remains UNTESTED: PA264's cited anonymous source returns 401; matched subject/style LoRA banks and CUDA image generation are unavailable. See `ma-925-estlora-timestep-selector/EXECUTION_BLOCKER.md`. Next P0 is MA-926 after this record.


MA-926 remains UNTESTED: no matched shared LoRA bank or subject evaluation images are available, and SDXL inference requires unavailable CUDA. No new-subject fidelity/retention/bytes comparison. MA-927/928 are P1; next P0 MA-929 StitchLLM connector sharing. See `ma-926-new-subject-mirror-code/EXECUTION_BLOCKER.md`.

MA-929 remains UNTESTED: no official StitchLLM source/checkpoints or native connector bank were found, so the mandatory native throughput control cannot run. MA-930 is the next P0 factorized model-stitching candidate. See `ma-929-stitchllm-connector-mirror/EXECUTION_BLOCKER.md`.


MA-930 scoped real-LM screen FAIL: rank-8 source × target × layer factorization reduced connector state 97.6% and MAC proxy 83.2%, but held-out target-tail KL/NLL drift was about 1.95× worse than independent affine controls; full deployment savings only 0.76%. This is not StitchLLM/semantic-equivalence evidence. See `ma-930-factorized-stitching-bridges/RESULTS.md`. Next P0 MA-931 portable feature transport.


MA-931 scoped TinyStories probe-transfer screen **FAIL**: factorized bridge retained 85.3% structural AP and 0.91% curated animal-lexical AP; independent affine retained 97.8% and 8.69%. Connector bytes fell 95.9%, full deployment only 0.375%. Probe/connector reload replay max abs error 0.0. This is not a PA242 reproduction or broad semantic claim. See `ma-931-sae-probe-feature-transport/RESULTS.md`. Next eligible P0 is MA-932 informational-alignment falsification.


MA-932 scoped analytic falsification **FAIL**: five constructed worlds had exact common-task output agreement, yet private-feature AUC was 1.0 native vs ~0.50 stitch/full affine; private-coordinate intervention response was 1.0 native vs 0.0 stitch. This rejects output matching as sufficient information-equivalence evidence in the toy construction only. See `ma-932-stitch-validity-falsification/RESULTS.md`. Next P0: MA-933 joint KV/residual transport.


MA-933 scoped TinyStories 1M→8M joint residual/KV screen **FAIL**: shared rank-8 chart cut connector bytes 97.3% vs independent affine, but mapped-cache next-token NLL delta was +3.90 vs +1.14 nat/token across three deterministic fresh seeds. Charging the required source model yields 167,755,967 B, 44.9% above target-only native and only 0.93% below independent full deployment. No GPU/serving claim. Amendment 01 implementation pilot is preserved; amendment 02 used fresh disjoint rows after fixing seed order. See `ma-933-joint-kv-residual-transport/RESULTS.md`. Next eligible P0 is MA-936; P1 MA-934/935 are skipped for now.


MA-936 remains **UNTESTED**: CUDA/NVIDIA GPU, official NerVast code/checkpoints/Fisher masks and video frames are unavailable, preventing native-mask-matched bitstream/RD/decode-FPS measurement. See `ma-936-nervast-mirror-private-chunk/EXECUTION_BLOCKER.md`. P1 MA-934/935 skipped; next P0 MA-937 HNeRV/NerVast scene×chunk factorization.


MA-937 remains **UNTESTED**: official HNeRV CPU smoke works, but upstream supplies only one 132-frame Bunny scene, so held-out scene×window combinations cannot be tested; NerVast native weights are absent. See `ma-937-nervast-scene-chunk-factorization/EXECUTION_BLOCKER.md`. Next P0 MA-938 (NerVast Fisher-guided private-vs-Mirror allocation).


MA-938 remains **UNTESTED**: no official NerVast weights/Fisher masks/video frames or CUDA; cannot measure post-NerVast private-vs-Mirror allocation or the bitstream/FPS frontier. See `ma-938-nervast-fisher-private-allocation/EXECUTION_BLOCKER.md`. Next P0 MA-939 HNeRV adaptive frame feature views.


MA-939 scoped HNeRV Bunny frame-coordinate screen **FAIL**: uint8 rank-2..16 codes reduced embedding bytes 59.6–78.1%, but held-out PSNR fell 13.09–15.44 dB and full decoder/model payload shrank only 0.16–0.20%; all coordinate rows exactly alias PCA. CPU only, one video, no bpp claim. See `ma-939-hnerv-frame-embedding-view/RESULTS.md`. P1 MA-940 skipped; next P0 MA-941 DCVC-UF chunk latent/frame views.


MA-941 remains **UNTESTED**: the CVPR paper is available, but official DCVC-UF source/checkpoint/entropy coder/bitstream were not found; CUDA is unavailable. Native coded-bit and chunk-parallel FPS comparison cannot run. See `ma-941-dcvc-uf-frame-views/EXECUTION_BLOCKER.md`. Next P0 MA-942 DCVC-UF frame-offset × QP factor.


MA-942 remains **UNTESTED**: no DCVC-UF 64-QP bank, entropy coder, bitstreams or CUDA; equal-rate BD-rate/FPS measurement cannot run. See `ma-942-dcvc-uf-frame-qp-factor/EXECUTION_BLOCKER.md`. Next P0 MA-943.


MA-943 remains **UNTESTED**: only a third-party DCVC-RT repository was found; its README reports pretrained inference failure, and it has no weights/data. No CUDA for the 1080p FPS/call audit. See `ma-943-dcvc-rt-rate-bank-mirror/EXECUTION_BLOCKER.md`. Next P0 MA-944 DCMVC reference-driven temporal context correction.


MA-944 remains **UNTESTED**: official DCMVC code/checkpoint/bitstreams/test video and CUDA are unavailable; the only repository hit was unrelated DGMVC. Native flow-orientation/context-compensation comparison cannot run. See `ma-944-dcmvc-reference-context-view/EXECUTION_BLOCKER.md`. Next P0 MA-945 CoANeRV shared-coordinate decoder.


MA-945 remains **UNTESTED**: official CoANeRV source exists but has no trained checkpoints or video datasets; no CUDA for random-query throughput/peak-memory measurement. See `ma-945-coanerv-shared-coordinate-code/EXECUTION_BLOCKER.md`. Next P0 MA-946 S-NVRC prefix video codec.


MA-946 remains **UNTESTED**: no official S-NVRC implementation, trained checkpoint, native nested-prefix bitstream or benchmark video; CUDA is also unavailable. See `ma-946-snvrc-prefix-view-mirror/EXECUTION_BLOCKER.md`. P1 MA-947 skipped; next P0 MA-948 scene-cut-triggered private residual.


MA-948 remains **UNTESTED**: only one Bunny scene is available, with no cut annotations or native NerVast/adaptive INR checkpoint; CUDA is absent. See `ma-948-video-scene-cut-private-birth/EXECUTION_BLOCKER.md`. P1 MA-949 skipped; next P0 MA-950 benchmark tournament.


MA-950 remains **UNTESTED**: only MA-939’s single HNeRV model-payload screen exists; no identical-content/equal-bitrate native bitstreams across codec families and no GPU for peak VRAM. See `ma-950-video-mirror-marginal-byte-tournament/EXECUTION_BLOCKER.md`. P1 MA-949 skipped; next P0 MA-951 group-equivariant convolution Mirror exception.


MA-951 scoped synthetic C4 screen FAIL: fixed phase missed preregistered task0/task1 quality retention on 2/3 fresh seeds and used 6,432 B vs 6,425 B independent heads; phase+private restored all tasks but cost 6,851 B. Exact C4 feature equivariance and serialized replay errors were 0.0. No natural-image or broad G-CNN claim. See `ma-951-gcnn-task-conditional-mirror-exception/RESULTS.md`. Next P0 MA-952: steerable CNN irrep-channel Mirror specialization.


MA-952 scoped synthetic e2cnn C4 screen FAIL: task×irrep code and ordinary per-channel gate averaged 71.7% on orbit tasks vs 100% independent readouts; Mirror payload was 22,917 B vs 22,781 B. Private residual did not restore orbit-task quality. Together with MA-951 this supports pausing the direct soft-symmetry task-readout family MA-953..960 pending structural redesign, not a broad equivariance conclusion. See [diagnostic](../../docs/phase2/C4_TASK_CONDITIONAL_MIRROR_DIAGNOSTIC_2026-11-13.md). Advance to different family P0 MA-961: fixed-synapse spiking threshold task views.


MA-961 scoped synthetic LIF threshold screen FAIL: affine task-index threshold code averaged 97.2% vs FP32 100% accuracy and used 2,581 B vs 2,101 B; direct int4 codes averaged 98.9% and used 2,299 B. Private residual restored labels at 2,809 B. Spike counts are simulator operations, not hardware energy. See `ma-961-fixed-synapse-spike-threshold/RESULTS.md`. Next P0 MA-962: task×time-step normalization Mirror view.


MA-962 scoped custom CPU LIF screen FAIL on structured rank-3 signature: rank-4 factors retained ~100% accuracy but saved only 4.2% bytes vs full, raised spikes 11% and first-correct latency 32%; shared TEBN already reached 99.94% with 720 B. Exact rank-4 Mirror/native factor alias. Initial generic-random development finding withdrawn after train/test K mismatch; corrected fresh generic run reached 100% full TEBN and 99.98% rank4, but still missed byte/spike gates. See `ma-962-task-time-tebn-view/RESULTS.md`. Next P0 MA-963 TACOS neuromodulator Mirror compression.


MA-962 amendment 04 correction: Astra audit found train/test generic-random K signatures differed in the first dev screen; that NOT ESTABLISHED call is withdrawn. Corrected dev and fresh use a shared per-world K bank. Fresh generic full TEBN reached 100%, rank4 99.98%; rank4 still saved only 4.2% bytes and raised spikes 25.1%. Retired interrupted seeds excluded. See `ma-962-task-time-tebn-view/RESULTS.md`.


MA-961 verification amendment: Astra found prior scores did not decode loaded thresholds and int4 codes were stored in uint8. Superseded scores remain in the experiment directory; corrected amendment 04 on fresh seeds 96131/33/37 scores decoded state and packs nibbles. Affine result 95.88% / 2,581 B vs FP32 100% / 2,101 B; packed int4 99.01% / 2,363 B. FAIL remains.


MA-963 remains UNTESTED: bounded source search found no official TACOS repository; paper/supplement do not specify executable per-synapse `m` increment/indexing or complete timing. No proxy SNN substituted. See `ma-963-tacos-neuromodulator-mirror-compression/EXECUTION_BLOCKER.md`. Skip blocked MA-963 and continue to P0 MA-964 membrane-tau/threshold factorized View.


MA-964 scoped fixed-core LIF oracle SVD screen FAIL: structured rank1 reproduced traces exactly but saved only 14.6% actual bytes, below gate; shared parameters are 220 B smaller at 96.98% agreement. Generic rank1/rank2 reached 91.5%/93.2% spike agreement. Mirror exactly aliases native SVD. No trained or energy claim. See `ma-964-lif-tau-threshold-factor/RESULTS.md`. Next P0 MA-965.

MA-965 remains UNTESTED (NOT ESTABLISHED / deferred): official EAS-SNN source exists, but no Gen1 data/checkpoint is locally available and CUDA/GPU is absent. No synthetic surrogate was substituted for the registered detection/mAP hypothesis. See `ma-965-eas-snn-event-sampler-mirror/EXECUTION_BLOCKER.md`. Skip this full experiment and advance to P0 MA-966 fine event timing / packet phase.

MA-966 scoped real-data D1 Vernier CPU screen FAIL: shared Mirror phase averaged 82.08% sign accuracy on unseen offsets 1–4; fixed periodic features averaged 83.14%, raw time 81.93%, and four independent encoders 83.56%. Mirror used 42,346 B vs 166,923 B independent but was 573 B larger than the plain shared raw-time model. Mirror phase and native per-window time offset had identical fresh predictions and 0.0 max logit difference. No pretrained PointTransformer or energy claim. See `ma-966-fine-event-timing-packet-phase/RESULTS.md`. Skip P1 MA-967; next P0 MA-968 spiking logical-MoE threshold specialists.

MA-968 scoped synthetic spiking threshold-specialist screen FAIL: on shared-synapse teachers Mirror scored 99.53% vs direct threshold bank 99.55% at 2,653 B; independent experts used 2,597 B. Mirror decodes exactly to native threshold conditioning (0.0 logit error). On generic synapse teachers Mirror scored 65.48%, rank-2 private residual 80.10%, independent top-1 experts 99.24%. No natural SNN or energy claim. See `ma-968-spiking-logical-moe-threshold/RESULTS.md`. Next P0 MA-969 shared/private spiking residuals.


MA-969 remains NOT ESTABLISHED: audit found sparse `scatter` overwrote shared synapses instead of adding residuals; MAC accounting mismatched dense execution, decoded replay was incomplete, and D1/independent-D2 scores were near chance. Preserve invalid run; correction requires a new amendment/ID and fresh audit data. See `ma-969-spiking-private-synapse-boundary/RESULTS.md`. MA-970 is P1; select next eligible P0.


MA-971 remains NOT ESTABLISHED: LightPro and suitable photonic simulation are unavailable, so optical quality, calibrated loss, programmed bits, switch energy, and latency cannot be measured. No CPU matrix proxy substituted. See `ma-971-lightpro-control-screen/README.md`. Skip physical MA-971; seek a software-testable P0 candidate.


MA-980 is NOT ESTABLISHED for Mirror-specific storage: an ideal simulated 4x4 phase family reconstructs exactly and saves bytes against dense operators, but direct native phase-bank payload is only 64 B larger due unequal key/metadata strings; matched-schema comparison was not rerun after fresh inspection. Mirror payload is 75.9% of dense, missing the <=50% gate. Physical energy/loss/switch/footprint not measured. See `ma-980-photonic-simulation-frontier/RESULTS.md`. Next inspect the next software-testable P0.


MA-981 synthetic clustered ULA screen FAIL: Mirror sector Views reached 2.869 bits/s/Hz at 10,401 B across three worlds, but native sector steering code matched outputs, bytes and operations exactly; 16-beam independent banks reached 2.879 bits/s/Hz at 18,277 B. The preregistered <=50% byte gate missed (56.9%). No measured channel, PA288 or RF energy claim. See `ma-981-wireless-beam-mirror-screen/RESULTS.md`.


MA-982 synthetic Type-II site-subspace screen FAIL: Mirror/native phase-parametric controls tie exactly at 2,273 B and 34 feedback bits/user; mean rate is 99.11% of full quantized CSI. Against stored per-site Type-II, model+online-feedback shrinks only 2.9% (below the 20% gate). No measured channel/PA289 reproduction/RF energy claim. See `ma-982-type2-site-subspace-mirror/RESULTS.md`.


MA-983 synthetic CsiNet-style domain screen FAIL: at 130 feedback bits/channel, rank-1 Mirror had 7.985 bits/s/Hz and -3.89 dB NMSE vs independent decoder 8.848 and -21.06 dB. Mirror state was 26,781 B and exactly matched ordinary embedding, while shared-only was 18,213 B. No PA291 or measured-channel claim. See `ma-983-csinet-domain-mirror-screen/RESULTS.md`.


MA-984 ideal RIS phase-code screen FAIL for Mirror-specific attribution: a 10-bit two-coordinate phase payload retained 99.73% of continuous rate and used 176 B vs 2,064 B for 2-bit full-element codes, but native phase-gradient control matched exactly. Every condition still updates all 64 physical elements. No PA290 or hardware energy/latency claim. See `ma-984-ris-phase-mirror-screen/RESULTS.md`.


MA-985 small synthetic MU-MISO/WMMSE screen FAIL: rank-2 AP×RIS factor reached 1.4709 mean WSR vs fixed-procedure full WMMSE 2.6888 (54.7%) and used 2,781 B vs 2,725 B. Power residual <=2.4e-7. Ordinary product control matches Mirror payload/hash/WSR exactly. This optimizes each synthetic configuration directly and is not held-out learned-policy generalization or PA290. See `ma-985-ap-ris-joint-mirror-screen/RESULTS.md`.

## Current sequence handoff — 2026-11-13

Wireless Mirror candidates MA-986..989 are paused for structural redesign; their registry rows remain UNTESTED. MA-981/982 consecutively alias native steering/Type-II controls, and MA-983..985 repeat the native-control alias with embedding, phase-gradient, and product-code controls. See [wireless family diagnostic](../../docs/phase2/WIRELESS_MIRROR_FAMILY_DIAGNOSTIC_2026-11-13.md). MA-990 through MA-993 spatial-audio HRTF candidates are deferred as UNTESTED because the required SONICOM measurements are unavailable in this workspace. MA-996/997 are consecutive scoped synthetic FAILs in atomistic material-code lanes: both preserve conservative forces but exactly alias native low-rank/shared-mask controls and miss the byte gate. MA-998 is paused UNTESTED pending a structurally distinct species/environment insertion. No official MACE-MP/PA300 result. See both RESULTS.md files. MA-999 is a scoped synthetic FAIL: same-coordinate LJ potential is invariant across T/P; shared-only is exact and Mirror adds bytes. No MatterSim/NPT claim. See its RESULTS.md. MA-1000 synthetic energy-gradient audit is PROMISING for physical validity only: 3 fresh worlds pass force-gradient and rotation checks, while the separate-force negative control fails; native rank-2 aliases and no compression claim is made. See its RESULTS.md. MA-1001 is PROMISING only for synthetic NVE stability: all 3,000-step LJ rollouts stayed stable and exactly matched native coefficients, while Mirror storage and compute increased. No trained-model claim. See its RESULTS.md. Continue at MA-1003 (reactive-surface few-shot adaptation); MA-1002 is P1.


## MA-1003 result update — 2026-11-14

MA-1003 is a development-gate FAIL on dedicated branch `research/ma-1003-reactive-surface-mirror-20261114`. Rank-2/4-shot improves calibrated energy error vs frozen MACE-MP but worsens force error; independent readout is substantially better. Mirror exactly aliases native low-rank factorization. Its payload is 5,187 B vs 7,029 B independent (26.2% fewer), while adapter MAC proxy doubles. Stage-6 remains sealed after the failed gate; no barrier claim. Next eligible P0 by registry order: MA-1004. See `experiments/mirror_applications/ma-1003-reactive-surface-mirror/RESULTS.md`.


## MA-1004 development result — 2026-11-14

MA-1004 is a bounded development-gate FAIL on `research/ma-1004-off-orbit-private-residual-20261114`. On 8-shot support and 128 uracil development rows, rank-2 source-SVD Mirror gives .25488 eV/A force-component MAE; four private coordinates improve to .24943, still worse than the same-shot scalar gate (.24178) and direct 16-coordinate update (.24388). Actual serialized payloads are 3,097 B for Mirror+private versus 1,769 B direct-16 and 1,957 B scalar gate (plus common 32,581,838 B MACE-MP prior). Fresh remains sealed. One seed, one readout slice, force-only; no PA300 training/full FT or energy-quality claim. Continue to next eligible P0, MA-1006. See `experiments/mirror_applications/ma-1004-off-orbit-private-residual/RESULTS.md`.


## MA-1006 development result — 2026-11-14

MA-1006 is a synthetic development-gate FAIL after the fair tied-pretraining rerun. On 16 scanner-B cases, Givens Mirror NMSE is .160418 vs hard tie .160539 (0.076% relative gain) and same-size scalar gate .155246; independent FT is .092474 at 2× payload. Hard tying itself saves 49.9% bytes and slightly beats the independent frozen model on this synthetic split. Development checkpoint replay is exact; fresh remains sealed. No fastMRI acquisition benchmark or clinical claim. Next P0: MA-1007. See `experiments/mirror_applications/ma-1006-varnet-mirror/RESULTS.md`.


## MA-1007 development result — 2026-11-14

MA-1007 is a development-gate FAIL on `research/ma-1007-modl-iteration-mirror-20261114`. The hidden-channel Givens Mirror has NMSE .047501, equal to hard-tied MoDL (.047493) and worse than same-size per-step scalar lambda (.047129); its serialized payload is 6,861 B vs scalar control 6,609 B. Independent fine-tuning reaches .024894 at 16,810 B. Checkpoint replay is exact and fresh remains sealed. This is synthetic mechanism evidence, not a fastMRI or clinical result. The MRI/inverse-operator family has now produced two consecutive Givens-denoiser-view FAILs against simple scalar controls; record the shared cause and redesign rule before continuing in this family. MA-1008 is a different registry family and was tested next. See `experiments/mirror_applications/ma-1007-modl-iteration-mirror/RESULTS.md`.


## MA-1008 development result — 2026-11-14

MA-1008 is a bounded synthetic development-gate FAIL on `research/ma-1008-contrast-coil-factor-mirror-20261114`. In a 3×3 contrast-coil grid with (2,2) withheld, five additive Givens coordinates produce NMSE .021623 vs .021697 hard sharing and .021537 matched factorized scalar; target full fine-tune reaches .015390. Actual matched inference payloads are 10,129 B for both the eight-code bank and five-coordinate Mirror chart (0% savings). Observed-cell reconstruction is retained; fresh remains sealed. Synthetic mechanism evidence only, not fastMRI/acquired MRI or clinical performance. Next P0 by registry order: MA-1009. See `experiments/mirror_applications/ma-1008-contrast-coil-factor-mirror/RESULTS.md`.


MA-1009 is a bounded synthetic DUNE-z scanner-view FAIL: the Givens code improves NMSE only 0.000602% vs native hard sharing and increases the complete two-scanner payload by 252 B (6,217 vs 5,965 B); both are effectively tied. Mirror misses the frozen 5% gate. Exact data consistency/replay pass; fresh remains sealed, no acquired MRI/clinical claim. See `experiments/mirror_applications/ma-1009-dune-representation-chart/RESULTS.md`. Next P0: MA-1010.


MA-1010 is a bounded synthetic D2SA-style MRI TTA FAIL. Givens views use 4 compact coordinates versus 72 FiLM distribution/slice coordinates, but complete per-volume bytes drop only 3.25% (5,709 vs 5,901 B); Mirror NMSE .6951 is worse than frozen sharing .6807 and independent adaptation .6790. Fresh remains sealed; no acquired MRI or official D2SA reproduction. See `experiments/mirror_applications/ma-1010-d2sa-mirror-tta/RESULTS.md`. Next P0: MA-1011.


MA-1011 is a bounded analytic synthetic multi-contrast INR FAIL. The Givens code misses native continuous-TI quality (NMSE 2.646 vs 1.144) and saves only 0.73% actual bytes vs FiLM; fresh remains sealed and there is no acquired MRI claim. See `experiments/mirror_applications/ma-1011-multicontrast-inr-mirror/RESULTS.md`. Next P0: MA-1012.


MA-1012 is a bounded synthetic three-site multi-coil calibration FAIL. Givens Mirror beats FiLM and the underexposed private-tune control on NMSE, but hard frozen sharing is better (.6313 vs .7008), and Mirror saves only 1.16% actual bytes vs FiLM (5,457 vs 5,521 B). Fresh remains sealed; no acquired scanner claim. See `experiments/mirror_applications/ma-1012-scanner-site-mirror/RESULTS.md`. Next P0: MA-1013.


MA-1013 is a bounded synthetic SSDU scan-code FAIL. The train/heldout mask audit passes, but Givens Mirror loses to frozen sharing (.6840 vs .6455 NMSE) and a same-size native affine code (.6098); three-scan payload is identical to affine and only 1.16% below FiLM. Fresh remains sealed; no acquired MRI claim. See `experiments/mirror_applications/ma-1013-ssdu-mirror-code/RESULTS.md`. Next P0: MA-1014.


### MA-1059 AM-01 correction — 2026-11-26

The earlier development FAIL is **invalidated**: code review found a pooled LoRA hook remained active during support-fold residual scoring and the residual estimator divided by the number of support windows twice. Those outputs remain under `ma-1059-time-series-view-geometry/runs/dev/invalidated_hook_residual/`. Corrected run: Mirror MASE 4.551984 vs native 4.607814 and pooled LoRA 4.633805; one-angle Mirror gains 1.77% over pooled. The support-fold relative-gain selector chooses 0.025 and applies private trend state to 2/16 development series (12.5%). Actual Mirror state is 35,138 B, full payload 33,624,862 B; fresh configuration is frozen and all 24 audit numeric series remain unopened. Six tests and actual payload-byte verification pass. See `ma-1059-time-series-view-geometry/AUDIT_FREEZE.json`. Status is SCREENING pending fresh audit; no quality or capacity conclusion yet.

### MA-1058 result — 2026-11-25

MA-1058 is a scoped FAIL on official Chronos-T5-Tiny and held PEMS-BAY sensor IDs 62–77. Mirror adapter state is 35,310 B (6.34% of independent rank-2 LoRA's 557,410 B) but full payload savings are only 1.53%. Audit MASE is 3.1983/3.1232 vs independent LoRA 2.6652/2.6279; same-cost diagonal is better than Mirror by 0.47%/0.31%. All 16 saved metric rows and 32 payload byte totals replay. Five first-query stochastic redraws at seed 105804 were nonidentical, disclosed in the verification record. Scope is one traffic network/calendar range; no capacity claim. See `ma-1058-chronos-coldstart-view/RESULTS.md`. Next eligible P0: MA-1059 (PA328/PA330/PA335).

### MA-1057 result — 2026-11-25

MA-1057 is a scoped FAIL on official Moirai-1.1-R-small and PEMS-BAY sensors 14–21. Two audit sampling seeds on held 15-minute×1-hour forecasts: factorized calibration CRPS 7.347/7.201 vs native 1.878/1.788 and seasonal naive 1.733/1.733. Factorization is exactly an additive-log reparameterization; corrected method state is 772 B vs 759 B additive, including normalization and metadata. Full results and verification are in `ma-1057-mixed-rate-frequency-horizon/RESULTS.md`. Next eligible P0: MA-1058.
