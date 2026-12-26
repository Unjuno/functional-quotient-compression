# MA-1073 · Shared codebooks for user and movie fields

**H · Hypothesis.** A field rotation of a shared QR codebook should add ≥.005 AUC over matched controls while retaining user and movie dependence and meeting quality, storage and throughput gates.

**T · Facts.** ML-32M panels E and F, 2 development and 3 fresh seeds in each panel. [Freeze](FREEZE.json) after 148 development cases. All 37 methods ran in six audit blocks. Two fields, 16 dimensions, independent full/QR/TT, DHE, movie rate, three sharing layouts, two budgets and five heads. The earlier [ML-1M pilot](initial_feasibility/STATUS.md) is separate.

**D · FAIL.** Selected rotation AUC .618494 / .607414 vs free blocks .618901 / .607583 and independent QR product .679900 / .635535. Rotation consumed 50,744 / 59,076 B. TT4 used 42,241 / 49,581 B at .675279 / .646007. All six primary AUC tests failed. [Results](RESULTS.md) · [Verification](VERIFICATION.json) · [Deployment-only follow-up](packaging/RESULTS.md).

**C · Interpretation.** The diagonal baseline misses a bilinear interaction. The two rotations can be expressed exactly by a learned block of the same dimension. Every measured fold had logit error below 5×10⁻⁷.

**U · Unresolved.** Other readouts, learned partitions, other services, near-convergence and optimized TT performance. The utility of a user field depends on support. No independent capacity or general failure of Mirror is established.
