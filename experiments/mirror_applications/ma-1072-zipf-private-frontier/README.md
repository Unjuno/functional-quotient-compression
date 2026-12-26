# MA-1072 — Zipf-aware Mirror/private frontier

This experiment asks whether a small item-specific Mirror coordinate can improve the rare-item quality/storage frontier over a shared DHE embedding decoder and simple private residual/replacement controls.

**H:** train-only item allocation plus Mirror may improve chronological future rare-item utility over byte-matched ordinary controls.

**T:** Development-only MovieLens 1M GMF/DHE screen; chronological train/dev split after excluding prior MA-1063/1064 audit pairs; seeds 107200/107201, one epoch; shared, residual, replacement, Mirror, Mirror+residual; cutoff, top-frequency budget, and dev-half utility allocation. No audit opened.

**D:** NOT ESTABLISHED. Mirror+residual's development rare<=5 AUC gain over residual was about 0.00095, below the preregistered +0.005 gate. The payload serializer omits complete fixed hash reconstruction costs, so no compression claim is supported.

**C:** Ordinary residual/replacement and fixed-budget allocation explain the small changes; the result is a short learning-efficiency screen, not capacity.

**U:** Complete exact payload serializer, convergence-matched controls, independent table, latency, and a corrected utility allocator are needed before any fresh test. Details and limitations are in STATUS.md.
