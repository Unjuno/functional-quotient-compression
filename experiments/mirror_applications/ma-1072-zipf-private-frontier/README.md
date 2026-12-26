# MA-1072 · Where do private item bytes help?

**H · Hypothesis.** At a limited byte budget, allocate private state from training-time evidence of future value. An ID-specific rotation of DHE embeddings must beat matched gain, additive, replacement and popularity controls on later tail ratings while preserving the head, total quality and throughput.

**Mirror insertion.** Apply eight adjacent rotations to a frozen 16-dimensional item vector before generalized matrix factorization. The user embedding and prediction head stay fixed. An optional translation tests the limit of per-item private state. The lookup stores an int32 key and the actual code per selected item. The [protocol](PROTOCOL.json) covers the selection rule and six allocations at each of three budgets. One primary choice will be locked before audit.

**T · Design.** Use two user- and time-separated panels from GroupLens [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/). Harper and Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS (2015), [doi:10.1145/2827872](https://doi.org/10.1145/2827872). [Research terms](https://files.grouplens.org/datasets/movielens/ml-32m-README.html) apply, including restrictions on commercial use. No endorsement is implied. Study only observed ratings. Raw records, weights, ID maps and predictions stay outside version control.

**D · Decision.** See [STATUS.md](STATUS.md).

**C · Alternative.** An item bias or private embedding may recover the same gain. For fixed base vector v and item angles R, any Rv + b equals v + (Rv + b − v). With an unrestricted 16-vector residual the angles cannot extend the representable set. Pure rotations trade dimensionality against a norm and pair-energy constraint. The allocation rule and learning dynamics may still matter.

**U · Scope.** A CPU study cannot measure optimized GPU TT-Rec throughput. The panels share a service and possibly movie identities. Label imbalance, chronology, few observations per tail item and missing users constrain inference. No capacity claim.

## Prior art and deviations

- [PA338, DHE](https://arxiv.org/abs/2010.10784) already replaces lookup tables with a shared decoder. We charge hash coefficients and run that decoder for every query.
- [PA339, QR](https://arxiv.org/abs/1909.02107) already gives compact codes via complementary partitions. Both addition and product receive independent learned quotient and remainder tables.
- [PA340, TT-Rec](https://arxiv.org/abs/2101.11714) supplies a strong tensorized embedding control. We contract selected rows of three cores at two ranks with no data-dependent cache. No optimized GPU serving conclusion follows.

AM-02 preserves [the MovieLens 1M pilot](initial_feasibility/STATUS.md) and [its development records](initial_feasibility/runs/development.json). Its counter for excluded events was computed after filtering. It cannot establish the exclusion count. Its earlier “no audit opened” wording is too broad given exposure to aggregate tail information during feasibility. No pilot model is treated as a fresh comparison. The latest ML-1M rating timestamp is in February 2003. Every new event comes from 2014 or later. Details in [AMENDMENTS.md](AMENDMENTS.md).
