# MA-1074 · Development data only

**H** A 16-angle item update can track changing preferences with lower writable state and compute while beating simple sparse adaptation.

**T** The developer inspected label prevalence for MovieLens 1M after excluding prior audits. The first summary also printed the reserved final window. AM-01 retires those labels and corrects the audit flag. No model was trained.

**Fact** The four development windows have positive rates from 0.551 to 0.591. Some cutoff timestamps coincide.

**D** NOT ESTABLISHED. These aggregates cannot establish a useful adaptive function.

**C** Changes in the mix of users or items can move prevalence even with stable conditional preferences.

**U** Online controls, update bytes, cost, drift lag, and scores on an independent future period are open.
