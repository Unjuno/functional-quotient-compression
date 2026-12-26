# MA-1072 · Pre-audit diagnostic plan

This supplement was written after the first development panel-seed completed, before the end of development and before reading any audit labels. The following two descriptive analyses are excluded from selection and the primary gates. They do not change the predeclared comparison. They use only fitted or deterministically transformed outputs.

## Storage and inference identity

A static DHE decoder maps each individual movie ID to a single vector v. The selected item's effective embedding is Rv for a rotation or Rv + b with a translation. A replacement row stores that vector directly. With a frozen decoder there is no query-specific variation of v for the same movie. Test the transformation on the locked primary allocation and on its rotation-only and rotation-plus-translation variants using all six fresh panel and seed runs.

1. Read the paid source, keeping the original decoder and int32 key list. Compute each selected vector from its ID using the source decoder in evaluation mode, then apply the trained operator.
2. Store the effective 16-float vectors in the existing replacement codec. Serialize and restore it, with no original angles or residual coordinates retained. Compare every test logit after both models are decoded, including unallocated events. Accept maximum absolute error below 1e−5, accounting for possible differences in numeric order across batch sizes.
3. Record both canonical payload lengths, the re-encoded digest, and interleaved one-thread timings on the main timing batch for 8 warmups and 32 repeats per method. The direct replacement code uses the same DHE and head for ease of comparison. It still executes the base for the whole batch. This isolates the code change and is not a fully optimized service.

A pure rotation should use fewer bytes than this 16-vector re-encoding. Rotation plus translation should cost more. A fitted replacement row and a deterministically derived replacement can have different quality at fixed budget. A discrepancy between these two scores is optimization evidence, not an expansion of the reachable set.

## Allocation support

For each panel and allocator, record how many selected IDs actually occur in both training subperiods, how many have positive, zero or negative prospective utility, and what share of later tail and head observations they serve. For singleton IDs no history can span both training windows. Distinguish the support of the selection criterion from the number of stored codes. Record all budgets, do not retune or change the primary name.
