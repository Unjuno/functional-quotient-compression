# MA-1072 status

Phase: **development screening complete; not fresh-eligible**. No audit rows, labels, or pair IDs were opened.

## H — Hypothesis
A train-only frequency/utility allocation of compact item Mirror codes plus optional residuals improves future rare-item quality over the strongest matched ordinary private control, with actual payload and CPU throughput inside the preregistered bounds.

## T — What ran
- MovieLens 1M; official archive hash pinned in PROTOCOL. Previous MA-1063/1064 audit pairs excluded. Chronological 70/15/15 split; train 567,359, dev 121,577, audit 121,578 rows. Only train and dev were loaded.
- CPU PyTorch 2.6.0; seeds 107200/107201; one epoch screening. A shared DHE GMF base was trained once per seed. Tested shared DHE, selected-item residual, replacement, 16-angle Givens Mirror, and Mirror+32-value residual; cutoffs 5/20; top-frequency budget 256. Utility budget 256 ranked IDs from first chronological half of dev by label-entropy × sqrt(count), evaluated on the second half.
- No independent full-table trained model, optimizer-converged frontier, inference throughput, or p95 latency. This is a dev screen only.

## Facts (development only)
- On item-frequency<=5 dev slice (n=447), cutoff-5 Mirror+residual AUC was 0.60470 / 0.59599 across seeds; ordinary residual was 0.60351 / 0.59528; simple replacement was 0.60147 / 0.59497. Mean Mirror+residual gain over residual is about 0.00095, below the preregistered +0.005 fresh gate.
- On item-frequency<=20 dev slice (n=2,400), cutoff-20 Mirror+residual AUC was 0.55811 / 0.56800; residual 0.55654 / 0.56632; replacement 0.55618 / 0.56636.
- Overall logloss differences are small. Top-frequency budget 256 improves aggregate AUC/logloss, but its rare<=5 AUC tracks the shared baseline; this is not rare-item capacity evidence.
- Utility allocation based on a dev selection half did not replicate across the second-half dev seeds (rare<=5 AUC 0.62471 vs 0.57418), and has only 182 evaluated rows in that slice. It is unstable and not a frozen winner.
- Initial measured payloads include serialized `state_dict` plus selected ID and model metadata. However, fixed hash table values/indices/reconstruction state are not fully counted; bytes are provisional and cannot support compression claims. Full embedding table reference is 1,279,364 FP32 parameter bytes before serialization metadata.

## D — NOT ESTABLISHED
No fresh-world result. Development gain is below the gate; baseline runner lacks a complete actual-byte payload and latency comparison, so no pass/fail conclusion about the fresh hypothesis is made. Do not open audit.

## C — Strongest counter-hypothesis
Ordinary residual/replacement explains the small improvement; Mirror adds compute and its dev gain is too small to clear the preregistered margin. Frequency allocation may simply move capacity to IDs with more observations.

## U — Remaining checks
1. Fix a deployable serializer with exact deterministic hash reconstruction and charge all hash seeds/metadata and codes; verify round-trip byte exactness.
2. Train convergence-matched controls and independent full tables; measure CPU throughput/p95 latency.
3. Correct utility selection to use only train-derived per-ID utility, or preregister a new dev-only selection protocol and holdout.
4. Only after a complete development freeze and all controls/gates are implementable may fresh seeds 107210/107211 be considered.

Development artifacts are in `runs/development.json`; they're exploratory screening evidence only.
